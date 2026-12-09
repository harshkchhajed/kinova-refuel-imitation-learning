"""Closed-loop runner for the learned segment (G1c, G2, G3; REVIEW_dataset_train_plan.md section 3). Same scene,
randomization, setup (physical pick, randomized start), controller, live rendering (lag test, 0.1 s dt assert, frame-0
settle) and camera draw as segment.py. Per tick the action source sees what the dataset holds: the wrist JPEG just
written by the recorder and the state (6 joints + gripper binarized at 0.36), and returns 6 joint targets + a binary
gripper command.
- sources: --source act (policy_server.py, LeRobot ACT: chunk 50, 25 executed per query) or --source expert (the
  recorded training actions of the same seed, for the G1c runner smoke);
- hand-over: at the FIRST gripper-open command the scripted sequencer takes over: lock verdict (depth, turn) read
  before the open, then seg_contact.release + post_release (5 N pull);
- aborts: contact force (axial or lateral) over 25 N in a tick, a stall (arm moves < 0.05 deg in 10 ticks; first one:
  re-plan once, then abort after STALL_ABORT ticks), the 900-tick limit;
- per rollout: lock, depth at the turn start, off axis at the entry face, peak force, longest stall, steps, re-plans,
  in labels.sim.rollout and rollouts.jsonl; the recorder's video in OUT/_videos/.

    GPU=2 ./run3.sh policy_run.py --render 1 --lagtest --source expert --expert_dir out/v0_real/batch/A --seeds 2000 ...
    GPU=2 ./run3.sh policy_run.py --render 1 --lagtest --source act --ckpt PATH --mode nominal --seeds 900000 ..."""
import argparse, json, os, time  # noqa: E401

import cv2
import numpy as np

import p3env as E
import p2lib, randomize, seg_contact, seg_setup  # noqa: E401

ap = argparse.ArgumentParser()
ap.add_argument('--source', choices=('act', 'expert'), required=True)
ap.add_argument('--ckpt', default=None, help='logged; the server loads it')
ap.add_argument('--port', type=int, default=6071)
ap.add_argument('--expert_dir', default=None, help='expert source: folder with the recorded episodes of these seeds')
ap.add_argument('--ticks_max', type=int, default=900)
ap.add_argument('--stall_window', type=int, default=10)
ap.add_argument('--stall_deg', type=float, default=0.05)
ap.add_argument('--stall_abort', type=int, default=30, help='ticks of continued stall after the re-plan')
ap.add_argument('--force_abort_N', type=float, default=25.0)
ap.add_argument('--max_fail', type=int, default=0, help='early stop after this many non-locks (6 for a 15/20 gate)')
a, _ = ap.parse_known_args()
args = E.args
HELD = 0.36


class ExpertSource:
    def __init__(self, ep):
        z = np.load(os.path.join(ep, 'data.npz')); self.act = z['train_action'][z['train_keep']]; self.k = 0

    def reset(self):
        pass

    def __call__(self, state, wrist):
        a_ = self.act[min(self.k, len(self.act) - 1)]; self.k += 1
        return a_, self.k == 1 or (self.k - 1) % 25 == 0


class ActSource:
    def __init__(self, port):
        from multiprocessing.connection import Client
        self.c = Client(('127.0.0.1', port), authkey=b'kinova-p3-policy')

    def reset(self):
        self.c.send({'cmd': 'reset'}); self.c.recv()

    def __call__(self, state, wrist):
        self.c.send({'cmd': 'act', 'state': state.tolist(), 'wrist': wrist}); r = self.c.recv()
        return np.asarray(r['action'], float), r['new_chunk']


def source_for(seed):
    if a.source == 'act':
        return SRC
    ep = [d for d in os.listdir(a.expert_dir) if d.endswith(f'_s{seed:06d}')][0]
    return ExpertSource(os.path.join(a.expert_dir, ep))


def rand_for(seed):
    if a.source == 'expert':                     # the recorded draw: same start, physics and look as the source
        ep = [d for d in os.listdir(a.expert_dir) if d.endswith(f'_s{seed:06d}')][0]
        return json.load(open(os.path.join(a.expert_dir, ep, 'meta.json')))['labels']['sim']['rand']
    return randomize.sample(seed, args.mode, 0)


def run(seed):
    rand = rand_for(seed); ph = rand['phys']; src = source_for(seed); t0 = time.time()
    if E.new_episode(rand) is None:
        return {'seed': seed, 'refused': True}
    rb = np.random.default_rng(ph['est_bias_seed']); E.EST['T'], _ = p2lib.draw_bias(rb, E.U); E.EST['rng'] = rb
    name = f'{a.source}_{rand["mode"]}_s{seed:06d}'; rec = E.recorder(name)
    cam = None if (rand['look'] is None or rand['look'].get('nominal')) else rand['look']['camera']
    e = E.Ep(seed, rec, cam); e.seg_effort = (ph.get('physics') or {}).get('seg_effort_scale', seg_contact.SEG_EFFORT)
    fail = seg_setup.run_setup(E, e, ph)
    if fail:
        import shutil; shutil.rmtree(rec.dir, ignore_errors=True); return {'seed': seed, 'setup_failed': fail}
    e.recording = True; e.force_on = True; seg_contact.seg_controller(E, e, True)
    e.rel0 = np.linalg.inv(E.CH_EE.fk(E.q_meas()[E.ARM])) @ E.cap_T(); e.t_start = E.world.current_time
    E.settle_render(); e.begin('insert'); e.record(); src.reset()
    sgn = seg_contact.lock_sign(E, e.q_cmd); qs = [E.q_meas()[E.ARM].copy()]
    m = {'replans_watchdog': 0, 'new_chunks': 0, 'stall_run_max': 0, 'depth_at_turn_start_mm': None, 'abort': None, 'at_open': None}
    stall_run, replanned = 0, False
    for t in range(a.ticks_max):
        k = rec.frames() - 1
        wrist = cv2.cvtColor(cv2.imread(os.path.join(rec.dir, 'wrist', f'{k:06d}.jpg')), cv2.COLOR_BGR2RGB)
        q7 = np.asarray(rec.cols['qpos'][-1], float); state = np.r_[q7[:6], float(q7[6] >= HELD)]
        act, new = src(state, wrist); m['new_chunks'] += int(new)
        if act[6] < 0.5:                                         # first open command: the sequencer takes over
            d, lat, turn = seg_contact.lock_state(E, sgn); m['at_open'] = {'tick': t, 'depth_mm': round(d, 2), 'lat_mm': round(lat, 3), 'turn_deg': round(turn, 2)}
            break
        e.tick(act[:6], 1.0); qs.append(E.q_meas()[E.ARM].copy())
        d, lat, turn = seg_contact.lock_state(E, sgn)
        if m['depth_at_turn_start_mm'] is None and turn > 8.0:      # lock direction, beyond the +-3 deg start roll
            m['depth_at_turn_start_mm'] = round(d, 2)
        pk = e.F_steps_peak.get('insert', [0.0, 0.0])               # |axial| and lateral, max over the physics steps
        if max(pk) > a.force_abort_N:
            m['abort'] = f'force: axial {pk[0]:.1f} N, lateral {pk[1]:.1f} N'; break
        if len(qs) > a.stall_window and np.degrees(np.abs(qs[-1] - qs[-1 - a.stall_window]).max()) < a.stall_deg:
            stall_run += 1; m['stall_run_max'] = max(m['stall_run_max'], stall_run)
            if not replanned:
                src.reset(); replanned = True; m['replans_watchdog'] += 1
            elif stall_run > a.stall_abort:
                m['abort'] = f'stall: arm < {a.stall_deg} deg in {a.stall_window} ticks for {stall_run} ticks'; break
        else:
            stall_run = 0; replanned = False
    else:
        m['abort'] = f'tick limit {a.ticks_max}'
    e.end(m['abort'] is None and m['at_open'] is not None, f'policy segment: {m}')
    pr = None
    if m['at_open'] is not None:
        e.begin('release'); ok, txt = seg_contact.release(E, e); e.end(ok, txt)
        Tk = p2lib.cap_target(E.P, E.U, p2lib.tip_metrics(E.cap_T(), E.P, E.U)[0])
        e.begin('post_release'); pr = seg_contact.post_release(E, e, Tk, sgn); e.end(pr['locked'], f'post-release {pr}')
    seg_contact.seg_controller(E, e, False)
    ao = m['at_open'] or {}
    lock = bool(pr and pr['locked'] and ao.get('depth_mm', 0) >= E.TH['depth_mm'] and ao.get('turn_deg', 0) >= E.TH['turn_deg'])
    fp = {k: [round(v[0], 2), round(v[1], 2)] for k, v in e.F_steps_peak.items()}
    r = {'seed': seed, 'mode': rand['mode'], 'source': a.source, 'ckpt': a.ckpt, 'lock': lock, **m, 'post_release': pr,
         'off_axis_at_face_mm': None if e.face_lat is None else round(e.face_lat, 3), 'start_true': e.notes.get('start_true'),
         'peak_force_N': max([max(v) for v in fp.values()] or [0]), 'force_peaks_per_step_N': fp,
         'steps': rec.frames(), 'wall_s': round(time.time() - t0, 1)}
    rec.close({'success': lock, 'operator_label': False, 'real': False, 'pipeline': 'phase3 policy_run.py', 'failed_step': m['abort'],
               'steps': e.steps, 'note': json.dumps(r)[:2000], 'seconds': round(rec.frames() / 10, 1),
               'sim': {'version': E.V, 'seed': seed, 'rand': rand, 'rollout': r, 'thresholds': E.TH}})
    with open(os.path.join(E.OUT, 'rollouts.jsonl'), 'a') as fh:
        fh.write(json.dumps(r) + '\n')
    print(f'[policy_run] {json.dumps(r)}', flush=True)
    return r


SRC = ActSource(a.port) if a.source == 'act' else None
if args.lagtest and args.render:
    E.lagtest()
res, crashed = [], []
for s in args.seeds:
    try:
        res.append(run(s))
    except Exception:
        import traceback; traceback.print_exc(); crashed.append(s)
    nf = sum(not r.get('lock') for r in res) + len(crashed)
    if a.max_fail and nf >= a.max_fail:
        print(f'[policy_run] EARLY STOP: {nf} failures after {len(res) + len(crashed)} rollouts (gate impossible)', flush=True); break
n = sum(bool(r.get('lock')) for r in res)
print(f'[policy_run] locks {n}/{len(res)}, crashed {crashed}', flush=True)
print(f'[expert] exit_code {1 if crashed else 0}', flush=True)
E.app.close()
