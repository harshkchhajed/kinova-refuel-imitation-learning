"""Phase 3 segment recorder: randomized episodes of the LEARNED segment only (standoff -> align -> insert -> lock
-> release), for the hybrid policy (scripted search / pick / carry / coarse align, learned insert + lock).

    GPU=2 ./run3.sh segment.py --seeds 0 1 2 --render 1 --mode train --lagtest --out out/v0_real/seg_xxx
    GPU=1 ./run3.sh segment.py --seeds 0 1 2 --render 0 ...      (physics only: truth for render_replay.py)

Per episode: randomize.sample(seed, mode) -> dock moved, C1 + moved-dock probe, look applied -> physical pick and
move to the randomized start (seg_setup, not recorded) -> recording starts (frame 0 = the start state) -> seg_contact
align / insert / lock / release under one controller -> phase 2 gates -> ep_record episode (+ train_keep /
train_action, seg_data) with every draw in labels.sim.rand."""
import json, os, sys, time, traceback  # noqa: E401

import numpy as np

import p3env as E
import p2lib, randomize, seg_contact, seg_data, seg_setup  # noqa: E401

args = E.args


def run_episode(seed, repeat=0):
    rand = randomize.sample(seed, args.mode, 0); ph = rand['phys']
    name = f'{args.prefix}_{args.mode}_s{seed:06d}' + (f'_r{repeat}' if repeat else '')
    probe = E.new_episode(rand)
    if probe is None:
        return None
    rb = np.random.default_rng(ph['est_bias_seed']); E.EST['T'], bias = p2lib.draw_bias(rb, E.U); E.EST['rng'] = rb
    rec = E.recorder(name)
    cam = None if (rand['look'] is None or rand['look'].get('nominal')) else rand['look']['camera']
    e = E.Ep(seed, rec, cam); e.notes['probe'] = probe; e.notes['est_bias'] = bias; e.t_wall0 = time.time()
    e.seg_effort = (ph.get('physics') or {}).get('seg_effort_scale', seg_contact.SEG_EFFORT)
    fail = seg_setup.run_setup(E, e, ph); e.t_wall_setup = time.time() - e.t_wall0
    try:
        if fail is None:
            e.recording = True; e.force_on = True; seg_contact.seg_controller(E, e, True)
            e.rel0 = np.linalg.inv(E.CH_EE.fk(E.q_meas()[E.ARM])) @ E.cap_T()
            e.t_start = E.world.current_time                                        # t = s since the segment start
            if args.render:            # setup ticks render nothing: without this, frame 0 showed the home-pose warm-up
                e.notes['frame0_settle_renders'] = E.settle_render()   # one render_frame left frame 0 8-10 off (gate_live2)
            e.begin('insert'); e.record()                                           # frame 0 = the start state
            ok, text = seg_contact.insert(E, e, ph['expert']); e.end(ok, text)
            if not ok:
                fail = 'insert'
            else:
                e.begin('lock'); ok, text = seg_contact.lock(E, e); e.end(ok, text)
                e.begin('release'); ok, text = seg_contact.release(E, e); e.end(ok, text)       # guard + caps stay on
                ls = e.notes['lock_start']; e.begin('post_release'); pr = seg_contact.post_release(E, e, ls['Tc'], ls['sgn'])
                e.end(pr['locked'], f'post-release: {pr}')
    except E.MaxFrames:
        fail = f'max_frames {args.max_frames} (smoke run)'
    seg_contact.seg_controller(E, e, False)
    if e.rec.frames() == 0:                       # setup failed: nothing recorded, keep a log line only
        print(f'[ep {seed}] setup failed at {fail}; nothing recorded', flush=True)
        import shutil; shutil.rmtree(rec.dir, ignore_errors=True)
        return {'success': False, 'failed_step': fail, 'sim': {'setup_steps': e.setup_steps, 'rand': rand}}
    return finish(e, rec, rand, fail)


def finish(e, rec, rand, fail):
    TH = E.TH; lk = e.notes.get('lock', {}); reasons = []; pr = e.notes.get('post_release') or {}
    for st, (ax, la) in e.F_steps_peak.items():          # review must-fix 2: axial AND lateral, every recorded step
        if ax > TH['push_N'] or la > TH['push_N']:
            reasons.append(f'force in {st}: axial {ax:.1f} N, lateral {la:.1f} N (gate {TH["push_N"]} N each)')
    for w, txt, gm, gd in (('carry', 'grip gate -> start', TH['grasp_mm'], TH['grasp_deg']),
                           ('insert_lock', 'start -> end of lock', TH['grasp_mm'], TH['grasp_deg']),
                           ('lift_slip', 'fingers stalled -> grip gate', 1.0, 1.0),
                           ('close_centring', 'close start -> fingers stalled', 8.0, 5.0)):
        g_mm, g_deg, _ = e.win[w]
        if g_mm > gm or g_deg > gd:
            reasons.append(f'in-hand {w}: grasp point {g_mm:.2f} mm / {g_deg:.2f} deg > {gm} mm / {gd} deg ({txt})')
    tc = e.notes.get('table_force_close_N')
    if tc is not None and tc > TH['close_table_N']: reasons.append(f'close: table force {tc:.1f} N > {TH["close_table_N"]} N')
    # entry face 2 mm: logged only now (start errors beyond the clearance touch the wall on purpose, review must-fix 4)
    seated = lk.get('cap_turn_deg', 0) >= TH['turn_deg'] and lk.get('depth_mm', 0) >= TH['depth_mm'] and bool(pr.get('locked'))
    q = np.array(rec.cols['qpos']).reshape(-1, 7); g = np.array(rec.cols['cmd_grip'])
    _, _, tstats = seg_data.train_view(q, g)
    if not tstats['idle_gate_ok']: reasons.append(f'idle share {tstats["idle_share_kept"]} >= {seg_data.IDLE_MAX_SHARE}')
    success = fail is None and seated and not reasons
    ok_c, bad_c, n_c = E.scene_checks.colliders_ok(E.stage, E.COLL_REF)
    if not ok_c:
        print(f'[ep {e.seed}] NOT SAVED: colliders changed during the episode: {bad_c}', flush=True)
        import shutil; shutil.rmtree(rec.dir, ignore_errors=True); return None
    S = {'version': E.V, 'cfg_sha256': E.CFG_SHA, 'seed': e.seed, 'mode': args.mode, 'segment': True,
         'phase2_base': open(os.path.join(E.HERE, 'PHASE2_BASE.txt')).readline().strip(),
         'rand': rand, 'start_true': e.notes.get('start_true'), 'setup_steps': e.setup_steps,
         'controller': {'effort_scale': e.seg_effort, 'slow_last_mm': seg_contact.SLOW_ZONE * 1000, 'push_guard_N': TH['stop_N'], 'max_step_rad': seg_contact.MAX_STEP, 'lock_backoff_m': seg_contact.LOCK_BACKOFF,
                        'lat_gain': seg_contact.LAT_GAIN, 'neg_control_no_lock_turn': seg_contact.NEG_CONTROL, 'contact_N': seg_contact.CONTACT_N, 'keying_gate': [seg_contact.KEY_LUG_DEG, seg_contact.KEY_LAT_MM],
                        'note': 'one controller for the whole recorded segment (expert, open-loop replay, policy)'},
         'port_entry': [round(float(x), 5) for x in E.P], 'port_axis': [round(float(x), 5) for x in E.U],
         'inhand_after_pick_vs_nominal_capframe_mm_deg': e.notes.get('inhand_after_pick_vs_nominal_capframe_mm_deg'),
         'finger_after_pick': e.notes.get('finger_after_pick'), 'grasp_height': e.notes.get('grasp_height'),
         'push_force_peak_N': round(e.F_peak, 2), 'push_force_peak_tick_mean_N': round(e.F_peak_mean, 2),
         'drive_torque_force_peak_N': round(e.Fd_peak, 2), 'collider_probe': e.notes.get('probe'),
         'inhand_drift': {k: {'grasp_point_mm': round(v[0], 3), 'rotation_deg': round(v[1], 3), 'tip_equiv_mm': round(v[2], 3)}
                          for k, v in e.win.items()},
         'slip_mm': round(e.win['insert_lock'][2], 3), 'slip_carry_mm': round(e.win['carry'][2], 3),
         'robot_contact_outside_fingers': e.robot_contact, 'table_force_close_N': tc,
         'tip_off_axis_at_face_mm': None if e.face_lat is None else round(e.face_lat, 3),
         'insert': e.notes.get('insert'), 'lock': lk, 'keying_gate': e.notes.get('keying_gate'),
         'wall_contact': e.notes.get('wall_contact'), 'fingers_stalled_frame': e.notes.get('fingers_stalled_frame'),
         'frame0_settle_renders': e.notes.get('frame0_settle_renders'),
         'force_peaks_per_step_N': {k: {'axial_abs': round(v[0], 2), 'lateral': round(v[1], 2)} for k, v in e.F_steps_peak.items()},
         'force_def': 'contact force matrix (NORMAL forces only, no friction) of lock + box + panel on the cap: axial = along the port axis, lateral = the rest; max over physics steps',
         'depth_mm': lk.get('depth_mm'), 'turn_deg': lk.get('cap_turn_deg'), 'post_release': pr,
         'turn_after_release_deg': pr.get('turn_after_release_deg'), 'after_release_depth_mm': pr.get('after_release_depth_mm'),
         'lock_support_N': pr.get('lock_support_N'), 'released_cap_motion_mm': pr.get('released_cap_motion_mm'),
         'est_bias': e.notes.get('est_bias'), 'est_noise': {'sigma_mm': E.EST['sigma_mm'], 'sigma_deg': E.EST['sigma_deg']},
         'train': tstats, 'reject_reasons': reasons, 'rejected': bool(reasons), 'colliders_checked': n_c,
         'thresholds': TH, 'physics_hz': round(1 / E.dt), 'substeps_per_frame': E.SUB, 'bodies_sleep_threshold_0': E.n_awake,
         'wall_s': {'setup': round(e.t_wall_setup, 1), 'total': round(time.time() - e.t_wall0, 1)},
         'gripper_obs': 'qpos[:,6] = measured right_finger_bottom_joint clipped to %s; cmd_grip = binary command' % E.GCLIP}
    labels = {'success': bool(success), 'operator_label': False, 'real': False,
              'pipeline': 'isaac phase3 segment expert (segment.py)', 'failed_step': fail, 'steps': e.steps,
              'note': 'auto: ' + ('all checks passed' if success else '; '.join(reasons) or f'failed at {fail}' or 'not seated'),
              'seconds': round(rec.frames() / 10.0, 1), 'sim': S}
    meta = rec.close(labels)
    seg_data.add_train_keys(rec.dir)
    print(f'[ep {e.seed}] saved {rec.dir}: {meta["frames"]} frames (kept {tstats["kept"]}), success {success}, push {e.F_peak:.1f} N, '
          f'wall contact {e.notes.get("wall_contact")}, forces {S["force_peaks_per_step_N"]}, post {pr}, start {e.notes.get("start_true")}, '
          f'in-hand {json.dumps({k: [round(x, 2) for x in v] for k, v in e.win.items()})}, reasons {reasons}, fail {fail}, wall {S["wall_s"]}', flush=True)
    return labels


if __name__ == '__main__':
    if args.lagtest and args.render:
        E.lagtest()
    summary, crashed = [], []
    for i, s in enumerate(args.seeds):
        t0 = time.time(); r = args.seeds[:i].count(s)
        try:
            lab = run_episode(s, r)
        except Exception:
            traceback.print_exc(); sys.stderr.flush(); lab = None; crashed.append(s)
            print(f'[segment] EPISODE CRASHED seed {s} repeat {r}', flush=True)
        summary.append({'seed': s, 'repeat': r, 'wall_s': round(time.time() - t0, 1), 'crashed': s in crashed and lab is None,
                        'success': bool(lab and lab.get('success')), 'labels': lab})
        json.dump(summary, open(os.path.join(E.OUT, f'run_summary_{args.seeds[0]}_{args.seeds[-1]}.json'), 'w'), indent=1)
    print(f'[segment] done, crashed {crashed}, wall {time.time() - E.T0_WALL:.0f} s', flush=True)
    print(f'[expert] exit_code {1 if crashed else 0}', flush=True)     # run3.sh / exit_from_log.sh read this line
    E.app.close()
