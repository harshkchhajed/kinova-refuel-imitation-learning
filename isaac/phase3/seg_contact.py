"""Phase 3 learned segment, expert side (recorded): insert (approach from the randomized start + push) -> lock ->
release, then the post-release checks. ONE controller for the whole segment, the same in rollout.py: arm effort caps
SEG_EFFORT x URDF and the 12 N true-push guard, on from the first recorded frame through the release.

Phase 2 review (REVIEW_phase2.md) must-fix 4, how the expert does it:
- start errors beyond the 2.3 mm radial clearance: the expert corrects the lateral error only down to a per-episode
  DEADBAND (0.5-4 mm, randomize 'expert'), while it advances at a per-episode speed (2-5 mm/s). With a deadband above
  the clearance the cap meets the entry fillet / bore wall; on lock contact (lateral lock force > CONTACT_N) the
  expert drops its deadband to 0.3 mm and corrects while the guard holds the push (visible correction after a touch);
- the estimate has the per-episode bias plus per-tick noise (0.3 mm, 0.1 deg; p3env.cap_est);
- keying gate on that noisy estimate when the tip reaches 5 mm before the entry face: |lug| <= 3 deg and lateral
  <= 4 mm (real read 2.2 mm and passed). A failure is logged and the expert re-centres (deadband 0.3 mm) and holds
  the advance until the gate passes;
- floor: lock after HOLD ticks (0.3 s), no fixed step windows; lock = +30 deg about the axis with a min-jerk profile
  and the 1 mm back-off (the guard froze a preloaded lock, dev 711).
Must-fix 1 and 2: post_release() measures turn 1 s after the back-out and pulls the cap out with 5 N for 1 s."""
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

import p2lib

SEG_EFFORT, MAX_STEP, HOLD, LOCK_BACKOFF = 0.3, 0.004, 3, 0.001
SLOW_V, SLOW_ZONE = 2e-4, 0.003                       # m per tick (2 mm/s) within 3 mm of the floor
LAT_GAIN, CONTACT_N, KEY_LUG_DEG, KEY_LAT_MM, PULL_N = 0.15, 0.5, 3.0, 4.0, 5.0
# retention: under a 5 N pull the cap must come to rest (< 0.05 mm over the last 0.5 s) still >= 50 mm deep. The lug
# groove has axial play: a locked cap moved out 4.8 mm and stopped at 53.6 mm (gate20 first runs); NEG_CONTROL=1
# (no lock turn) shows what an unlocked cap does under the same pull.
PULL_MIN_DEPTH_MM = 50.0
NEG_CONTROL = os.environ.get('NEG_CONTROL') == '1'      # dev only: skip the lock turn (retention negative control)


def seg_controller(E, e, on=True):
    k = getattr(e, 'seg_effort', SEG_EFFORT)          # per-episode compliance draw (randomize 'physics'), nominal 0.3
    E.set_arm_effort_scale(e, k if on else 1.0); e.guard_N = E.TH['stop_N'] if on else None


def lock_sign(E, q0):
    dq = np.zeros(6); dq[5] = 1e-3
    return float(np.sign(p2lib.rotvec(E.CH_EE.fk(q0 + dq)[:3, :3] @ E.CH_EE.fk(q0)[:3, :3].T) @ E.U))


def lock_state(E, sgn):
    """depth (mm), lateral (mm) and turn (deg, lock direction) of the TRUE cap vs the keyed pose at its depth."""
    Tc = E.cap_T(); d, lat, _ = p2lib.tip_metrics(Tc, E.P, E.U)
    return d * 1000, lat * 1000, sgn * p2lib.turn_about(p2lib.cap_target(E.P, E.U, d), Tc, E.U)


def lateral(E, Tc):
    """Tip offset from the port axis as a 2-vector (port y, z) in m, and depth (m)."""
    ey = np.cross([0, 0, 1.0], E.U); ey /= np.linalg.norm(ey); ez = np.cross(E.U, ey); d = Tc[:3, 3] - E.P
    return np.array([d @ ey, d @ ez]), float(d @ E.U), ey, ez


def target(E, depth, o):
    ey = np.cross([0, 0, 1.0], E.U); ey /= np.linalg.norm(ey); ez = np.cross(E.U, ey)
    T = p2lib.cap_target(E.P, E.U, depth); T[:3, 3] += o[0] * ey + o[1] * ez
    return T


def insert(E, e, ex, max_ticks=900):
    X = E.X; v = ex['speed_mm_s'] * 1e-4; D = ex['deadband_mm'] * 1e-3; o0, d0, _, _ = lateral(E, X.cap_est())
    o_cmd = o0.copy(); d_cmd = d0; stopped = None; hist = []; stall = False; pauses = 0; n = 0; held = 0
    contact = {'ticks': 0, 'first_depth_mm': None, 'max_lock_lateral_N': 0.0, 'corrected': False}
    key = {'evaluations': 0, 'failures': 0, 'first': None}; key_ok = False; key_wait = 0
    while n < max_ticks:
        n += 1
        if stopped is not None:
            e.tick(e.q_cmd); held += 1
            if held >= HOLD:
                break
            continue
        oe, de, _, _ = lateral(E, X.cap_est())
        if not key_ok and de >= -0.005:                                      # keying gate on the NOISY estimate
            Tc = X.cap_est(); lug = p2lib.turn_about(p2lib.cap_target(X.P, X.U, de), Tc, X.U)
            ok = abs(lug) <= KEY_LUG_DEG and np.linalg.norm(oe) * 1000 <= KEY_LAT_MM; key['evaluations'] += 1
            if key['first'] is None:
                key['first'] = {'lug_deg': round(lug, 3), 'lat_mm': round(float(np.linalg.norm(oe)) * 1000, 3), 'ok': bool(ok),
                                'true_lat_mm': round(p2lib.tip_metrics(X.cap_T(), X.P, X.U)[1] * 1000, 3)}
            if ok:
                key_ok = True
            else:
                key['failures'] += 1; D = 0.0003; key_wait += 1
                if key_wait > 30:
                    e.notes['keying_gate'] = key; return False, f'keying gate failed 30 ticks: {key}'
        r = np.linalg.norm(o_cmd)                                            # lateral command: shrink to the deadband
        if r > D:
            o_cmd = o_cmd - LAT_GAIN * (r - D) * o_cmd / r
        e.tick(e.correct(target(E, d_cmd, o_cmd), max_step=MAX_STEP))
        depth = lateral(E, X.cap_est())[1]
        if e.lock_lat_tick > CONTACT_N and depth < X.FLOOR - 0.002:          # touched the fillet / bore wall
            contact['ticks'] += 1; contact['max_lock_lateral_N'] = round(max(contact['max_lock_lateral_N'], e.lock_lat_tick), 3)
            if contact['first_depth_mm'] is None:
                contact['first_depth_mm'] = round(depth * 1000, 2)
            if D > 0.0003:
                D = 0.0003; contact['corrected'] = True
        near_floor = depth >= X.FLOOR - 0.002
        if near_floor and (e.F_tick[1] >= X.TH['floor_N'] or e.froze):
            stopped = (e.nt - e.k0, depth, e.F_tick[1]); e.q_cmd = X.q_meas()[X.ARM].copy()
        elif e.froze or e.F_tick[1] > X.TH['stop_N']:
            e.q_cmd = X.q_meas()[X.ARM].copy(); d_cmd = depth; pauses += 1
        elif key_ok or de < -0.005:                    # 2 mm/s in the last 3 mm (owner 12-08: 30.5 N floor impact at 4.8 mm/s)
            d_cmd = min(d_cmd + (min(v, SLOW_V) if d_cmd >= X.FLOOR - SLOW_ZONE else v), X.FLOOR + 0.001)
        hist.append(depth)
        if len(hist) > 50 and hist[-1] - hist[-51] < 0.001 and depth < 0.055:
            stall = True; break
    Tc = X.cap_T(); depth, lat, tilt = p2lib.tip_metrics(Tc, X.P, X.U)
    e.notes['keying_gate'] = key; e.notes['wall_contact'] = contact
    e.notes['insert'] = {'stop': None if stopped is None else {'tick_in_step': stopped[0], 'depth_mm': round(stopped[1] * 1000, 2),
                                                               'F_N': round(stopped[2], 2)},
                         'stall': stall, 'force_pauses': pauses, 'depth_mm': round(depth * 1000, 2), 'lat_mm': round(lat * 1000, 3),
                         'start_lat_est_mm': round(float(np.linalg.norm(o0)) * 1000, 3), 'deadband_mm': ex['deadband_mm'],
                         'speed_mm_s': ex['speed_mm_s'], 'ticks': n}
    ok = (not stall) and stopped is not None and depth * 1000 >= X.TH['depth_mm']
    return ok, (f'start lateral (estimate) {np.linalg.norm(o0) * 1000:.1f} mm, deadband {ex["deadband_mm"]} mm, '
                f'{ex["speed_mm_s"]} mm/s; keying gate {key["first"]}, failures {key["failures"]}; wall contact {contact}; '
                f'tip {depth * 1000:.1f} mm in, {lat * 1000:.2f} mm off the axis, tilt {tilt:.2f} deg' + (' STALL' if stall else ''))


def lock(E, e, n_frames=30):
    X = E.X; q0 = e.q_cmd.copy(); off = q0 - X.q_meas()[X.ARM]
    T0 = X.CH_EE.fk(X.q_meas()[X.ARM]); Tc0 = X.cap_T(); sgn = lock_sign(E, q0); seed = X.q_meas()[X.ARM]
    e.notes['lock_start'] = {'Tc': Tc0, 'sgn': sgn}
    for i in range(n_frames):
        th = sgn * np.radians(0.0 if NEG_CONTROL else 30.0) * p2lib.smoothstep((i + 1) / n_frames)   # min-jerk (review 3.4)
        Rr = np.eye(4); Rr[:3, :3] = R.from_rotvec(X.U * th).as_matrix()
        Tw = p2lib.trans(-X.U * LOCK_BACKOFF * min(1.0, (i + 1) / 5)) @ p2lib.trans(X.P) @ Rr @ p2lib.trans(-X.P) @ T0
        seed, _ = p2lib.ik(X.CH_EE, Tw, seed); e.tick(seed + off)
    Tc = X.cap_T(); depth, lat, _ = p2lib.tip_metrics(Tc, X.P, X.U)
    turn = sgn * p2lib.turn_about(Tc0, Tc, X.U); j6 = np.degrees(e.q_cmd[5] - q0[5])
    e.notes['lock'] = {'cap_turn_deg': round(turn, 2), 'cap_turn_vs_keyed_deg': round(lock_state(E, sgn)[2], 2),
                       'joint_6_cmd_deg': round(float(j6), 2), 'depth_mm': round(depth * 1000, 2), 'sign': sgn}
    ok = turn >= X.TH['turn_deg'] and depth * 1000 >= X.TH['depth_mm']
    return ok, f'Lock: joint_6 {j6:+.1f} deg in {n_frames / 10:.1f} s (cap at {turn:+.1f} deg, depth {depth * 1000:.1f} mm)'


def release(E, e, n_open=7, n_back=47):
    for _ in range(n_open): e.tick(e.q_cmd, 0.0)
    T0 = E.CH_EE.fk(e.q_cmd)
    for i in range(n_back):
        w = p2lib.smoothstep((i + 1) / n_back)
        qt, _ = p2lib.ik(E.CH_EE, p2lib.trans(-E.U * 0.10 * w) @ T0, e.q_cmd); e.tick(qt)
    e.notes['backout_end_frame'] = e.rec.frames()
    return True, 'gripper open, hand backed out 10 cm along the port axis'


def post_release(E, e, Tc_lock0, sgn, n_hold=11, n_pull=10):
    """1.1 s hold (recorded: the lock-contact check, phase 2), then turn / depth 1 s after the back-out vs the cap pose
    at the lock start, then a 5 N pull out along the axis for 1 s (NOT recorded; phase 2 review must-fix 1)."""
    n0 = e.rec.frames()
    for _ in range(n_hold): e.tick(e.q_cmd)
    Tc = E.cap_T(); d, lat, _ = p2lib.tip_metrics(Tc, E.P, E.U)
    turn = sgn * p2lib.turn_about(Tc_lock0, Tc, E.U)
    mot = max(float(np.linalg.norm(p - e.cap_pos[n0]) * 1000) for p in e.cap_pos[n0:n0 + n_hold])
    sup = float(np.mean(e.support[n0:n0 + n_hold - 1]))
    rec_was, fo = e.recording, e.force_on; e.recording = False; e.force_on = False      # the pull is not gated
    e.ext_F = -E.U * PULL_N; P0 = Tc[:3, 3].copy(); path = []
    for _ in range(n_pull):
        e.tick(e.q_cmd); path.append(float((P0 - E.cap_T()[:3, 3]) @ E.U) * 1000)
    e.ext_F = None; e.recording, e.force_on = rec_was, fo
    Tp = E.cap_T(); out = path[-1]; dp = p2lib.tip_metrics(Tp, E.P, E.U)[0] * 1000
    rest = max(path[-5:]) - min(path[-5:])           # mm over the last 0.5 s of the pull: the lug holds it
    r = {'after_release_depth_mm': round(d * 1000, 2), 'turn_after_release_deg': round(turn, 2),
         'released_cap_motion_mm': round(mot, 4), 'lock_support_N': round(sup, 3),
         'pull': {'force_N': PULL_N, 'seconds': n_pull / 10, 'moved_out_mm': round(out, 3), 'depth_after_mm': round(dp, 2),
                  'motion_last_0p5s_mm': round(rest, 4), 'path_mm': [round(x, 3) for x in path]}}
    w = float(E.cfg['cap']['mass']) * 9.81
    r['locked'] = bool(d * 1000 >= E.TH['depth_mm'] and turn >= E.TH['turn_deg'] and mot < 0.05 and sup >= 0.3 * w
                       and rest < 0.05 and dp >= PULL_MIN_DEPTH_MM)
    e.notes['post_release'] = r
    return r
