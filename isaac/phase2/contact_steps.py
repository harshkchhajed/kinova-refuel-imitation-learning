"""Contact steps of the phase 2 expert (insert, lock). X = the expert's context (cap_T, cap_est, q_meas, P, U, TH,
FLOOR, ARM, CH_EE, set_arm_effort_scale); e = the running episode (expert.Ep)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

import p2lib


def insert(e, n_frames, X):
    """Keying gate, then 3 mm/s on the axis (closed loop) to the floor like the real insert (tip -60.3 mm); stop on floor
    CONTACT (>= 1 N within 2 mm of the floor), force-limited advance at 12 N, hold at the measured depth."""
    Tc = X.cap_est(); depth, lat, tilt = p2lib.tip_metrics(Tc, X.P, X.U)          # the gate decides on the estimate
    roll = p2lib.turn_about(p2lib.cap_target(X.P, X.U, depth), Tc, X.U)
    Tt = X.cap_T(); td, tlat, ttilt = p2lib.tip_metrics(Tt, X.P, X.U); troll = p2lib.turn_about(p2lib.cap_target(X.P, X.U, td), Tt, X.U)
    e.notes['keying_gate'] = {'est': {'lug_deg': round(roll, 3), 'lat_mm': round(lat * 1000, 3), 'tilt_deg': round(tilt, 3)},
                              'true': {'lug_deg': round(troll, 3), 'lat_mm': round(tlat * 1000, 3), 'tilt_deg': round(ttilt, 3)}}
    gate = (f'keying gate (estimate): lug {roll:+.1f} deg, tip {lat * 1000:.1f} mm off the axis, tilt {tilt:.2f} deg at '
            f'{-depth * 1000:+.1f} mm; TRUE lug {troll:+.1f} deg, tip {tlat * 1000:.2f} mm, tilt {ttilt:.2f} deg')
    if abs(roll) > 3.0 or lat * 1000 > 2.0:
        return False, gate + ': FAIL'
    for _ in range(15): e.tick(e.correct(p2lib.cap_target(X.P, X.U, X.TH['standoff'])))
    # compliance stand-ins (dev4: 193 N peak, 53 N hold from a wound-up joint command against the floor):
    # effort caps x0.3 while inserting (first joint saturates at ~18 N along the axis) and a true-push guard checked
    # at EVERY physics step that freezes the command at the measured joints above 12 N
    X.set_arm_effort_scale(e, X.TH['insert_effort_scale']); e.guard_N = X.TH['stop_N']
    d_cmd = X.TH['standoff']; stopped = None; hist = []; stall = False; pauses = 0
    while e.rec.frames() - e.k0 < n_frames:
        if stopped is None:
            e.tick(e.correct(p2lib.cap_target(X.P, X.U, d_cmd)))
            depth = p2lib.tip_metrics(X.cap_est(), X.P, X.U)[0]          # expert decisions on the estimate
            near_floor = depth >= X.FLOOR - 0.002
            if near_floor and (e.F_tick[1] >= X.TH['floor_N'] or e.froze):
                stopped = (e.rec.frames() - e.k0, depth, e.F_tick[1])
                e.q_cmd = X.q_meas()[X.ARM].copy()       # first floor contact: command = measured pose, no stored spring
            elif e.froze or e.F_tick[1] > X.TH['stop_N']:
                e.q_cmd = X.q_meas()[X.ARM].copy(); d_cmd = depth; pauses += 1       # force-limited advance: unwind, retry
            else:
                d_cmd = min(d_cmd + X.TH['speed'] * 0.1, X.FLOOR + 0.001)
            hist.append(depth)
            if len(hist) > 50 and hist[-1] - hist[-51] < 0.001 and depth < 0.055:     # 5 s without 1 mm of progress
                stall = True; break
        else:
            e.tick(e.q_cmd)                              # hold the measured contact pose (guard still active)
    e.guard_N = None; X.set_arm_effort_scale(e, 1.0)
    Tc = X.cap_T(); depth, lat, tilt = p2lib.tip_metrics(Tc, X.P, X.U)
    e.notes['insert'] = {'stop': None if stopped is None else {'frame_in_step': stopped[0], 'depth_mm': round(stopped[1] * 1000, 2),
                                                               'F_N': round(stopped[2], 2)},
                         'stall': stall, 'force_pauses': pauses, 'depth_mm': round(depth * 1000, 2), 'lat_mm': round(lat * 1000, 3)}
    ok = (not stall) and depth * 1000 >= X.TH['depth_mm']
    return ok, gate + f'. Insert: tip {depth * 1000:.1f} mm in, {lat * 1000:.2f} mm off the axis, tilt {tilt:.2f} deg' + (' STALL' if stall else '')


def lock(e, n_frames, X):
    """+30 deg about the port axis (the real joint_6 move, same direction), 3.0 s, from the held insert pose."""
    q0 = e.q_cmd.copy(); off = q0 - X.q_meas()[X.ARM]
    T0 = X.CH_EE.fk(X.q_meas()[X.ARM]); Tc0 = X.cap_T()
    dq = np.zeros(6); dq[5] = 1e-3
    sgn = np.sign(p2lib.rotvec(X.CH_EE.fk(q0 + dq)[:3, :3] @ X.CH_EE.fk(q0)[:3, :3].T) @ X.U)
    seed = X.q_meas()[X.ARM]
    for i in range(n_frames):
        th = sgn * np.radians(30.0) * min(1.0, (i + 1) / n_frames)
        Rr = np.eye(4); Rr[:3, :3] = R.from_rotvec(X.U * th).as_matrix()
        Tw = p2lib.trans(X.P) @ Rr @ p2lib.trans(-X.P) @ T0
        seed, _ = p2lib.ik(X.CH_EE, Tw, seed); e.tick(seed + off)
    Tc = X.cap_T(); depth, lat, _ = p2lib.tip_metrics(Tc, X.P, X.U)
    turn = sgn * p2lib.turn_about(Tc0, Tc, X.U); j6 = np.degrees(e.q_cmd[5] - q0[5])
    e.notes['lock'] = {'cap_turn_deg': round(turn, 2), 'joint_6_cmd_deg': round(float(j6), 2), 'depth_mm': round(depth * 1000, 2)}
    ok = turn >= X.TH['turn_deg'] and depth * 1000 >= X.TH['depth_mm']
    return ok, f'Lock: joint_6 {j6:+.1f} deg in {n_frames / 10:.1f} s (cap at {turn:+.1f} deg, depth {depth * 1000:.1f} mm)'
