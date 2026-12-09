"""Phase 3 setup (NOT recorded): a physical pick, then the move to a randomized start at the standoff.

Fastest physically valid path we found: the cap stands untouched on the table, so the arm is placed (teleport, zero
velocity, gripper open) at the phase 2 pre-grasp (real frame 679 + the per-episode grasp shift) and settles 0.5 s.
From there phase 2's scripted steps run unchanged: approach (real 680-727), close_and_lift (727-793, 1.5 mm lift while
closing), grip_gate (finger 0.2-0.78, rise > 30 mm), grasp_home (809-858), carry (858-909, the real waypoints, so
the cap never sweeps the dock). Then the real align move (909-1037) with its residual ending on the START pose: the
nominal standoff (cap tip 50 mm out on the port axis) plus the start error draw (randomize.sample_phys 'start').
Every tick runs the same physics and 0.1 s assert as recording; the in-hand windows (close -> gate, gate -> start)
are tracked for the phase 2 grip and slip gates. E = the p3env module, e = its Ep."""
import numpy as np
from scipy.spatial.transform import Rotation as R

import p2lib


def grasp_shift(E, ih):
    """World transform of the hand so the pick yields the in-hand draw: cap frame offset (along pad y, toward palm z)
    and yaw about the cap axis (the hand turns by -yaw about the upright cap's axis)."""
    Tc0 = E.cap_T(); o = np.array([0.0, ih['along_pad_y_mm'], ih['toward_palm_z_mm']]) * 1e-3; c = Tc0[:3, 3]
    Ry = np.eye(4); Ry[:3, :3] = R.from_rotvec(-np.radians(ih['yaw_deg']) * Tc0[:3, 2]).as_matrix()
    return p2lib.trans(c) @ Ry @ p2lib.trans(-c) @ p2lib.trans(-Tc0[:3, :3] @ o)


def port_axes(U):
    ey = np.cross([0, 0, 1.0], U); ey /= np.linalg.norm(ey); return ey, np.cross(U, ey)


def start_target(E, st):
    """Nominal standoff cap pose + the start error: translation in the port frame, tilt about a direction perpendicular
    to the axis and lug roll about the axis, both about the cap tip."""
    Tso = p2lib.cap_target(E.P, E.U, E.TH['standoff']); ey, ez = port_axes(E.U)
    dp = (st['axial_mm'] * E.U + st['lat_y_mm'] * ey + st['lat_z_mm'] * ez) * 1e-3
    ph = np.radians(st['tilt_dir_deg'])
    Rp = R.from_rotvec(np.radians(st['tilt_deg']) * (np.cos(ph) * ey + np.sin(ph) * ez)) * R.from_rotvec(np.radians(st['roll_deg']) * E.U)
    T = np.eye(4); T[:3, :3] = Rp.as_matrix() @ Tso[:3, :3]; T[:3, 3] = Tso[:3, 3] + dp
    return T


def start_error(E, Tc):
    """TRUE start error of the cap vs the nominal standoff (port frame mm, tilt deg, lug roll deg)."""
    Tso = p2lib.cap_target(E.P, E.U, E.TH['standoff']); ey, ez = port_axes(E.U); d = Tc[:3, 3] - Tso[:3, 3]
    _, lat, tilt = p2lib.tip_metrics(Tc, E.P, E.U)
    return {'axial_mm': round(float(d @ E.U) * 1000, 3), 'lat_y_mm': round(float(d @ ey) * 1000, 3),
            'lat_z_mm': round(float(d @ ez) * 1000, 3), 'lat_mm': round(lat * 1000, 3), 'tilt_deg': round(tilt, 3),
            'roll_deg': round(p2lib.turn_about(Tso, Tc, E.U), 3)}


def joint_limits(E):
    import xml.etree.ElementTree as ET
    r = ET.parse(E.urdf).getroot(); L = {j.get('name'): j.find('limit') for j in r.findall('joint')}
    return np.array([[float(L[n].get('lower')), float(L[n].get('upper'))] for n in E.rc['arm_joints']])


def ik_continuation(E, T_goal, q_seed, n=10):
    """IK by small steps from FK(q_seed) to T_goal, each seeded with the last (dev2 seed 8: one jump from the real
    standoff joints landed on another branch with joint_4 at its -149 deg limit; the arm stalled 40 mm off)."""
    T0 = E.CH_EE.fk(q_seed); q = np.array(q_seed, float)
    rv = p2lib.rotvec(T_goal[:3, :3] @ T0[:3, :3].T)
    for k in range(1, n + 1):
        T = np.eye(4); T[:3, :3] = R.from_rotvec(rv * k / n).as_matrix() @ T0[:3, :3]
        T[:3, 3] = T0[:3, 3] + (T_goal[:3, 3] - T0[:3, 3]) * k / n
        q, err = p2lib.ik(E.CH_EE, T, q)
    return q, err


def teleport(E, q6, g=0.0):
    q = np.zeros(len(E.names)); q[E.ARM] = q6; q[E.GI] = g
    for n_, mm in E.rc['mimic'].items():
        q[E.names.index(n_)] = -(mm['gearing'] * g + mm['offset'])
    E.art.set_joint_positions(q); E.art.set_joint_velocities(np.zeros(len(E.names)))
    E.art.apply_action(E.ArticulationAction(joint_positions=np.r_[q6, g], joint_indices=np.r_[E.ARM, E.GI]))


def run_setup(E, e, ph):
    """Returns None on success (arm at the start, cap in hand), else the name of the failed setup step."""
    Qr, CH, a, sp = E.Qr, E.CH_EE, E.args, max(1, E.args.setup_speed)
    T_cap_table = E.cap_T(); Tsh = grasp_shift(E, ph['inhand'])
    q_g, _ = p2lib.ik(CH, Tsh @ CH.fk(Qr[726, :6]), Qr[726, :6])
    tip0 = E.FT.lowest_capz(q_g, T_cap_table) * 1000; raise_mm = 0.0
    if a.tip_clearance_mm is not None:      # phase 2 dev5: fingertips below the head close onto the 30 mm flange
        raise_mm = max(0.0, E.cfg['cap']['head_z_min'] * 1000 + a.tip_clearance_mm - tip0)
        Tsh = p2lib.trans([0, 0, raise_mm * 1e-3]) @ Tsh
    q_g, _ = p2lib.ik(CH, Tsh @ CH.fk(Qr[726, :6]), Qr[726, :6])
    e.notes['grasp_height'] = {'fingertip_lowest_capz_mm_sampled': round(tip0, 2), 'raise_mm': round(raise_mm, 2),
                               'fingertip_lowest_capz_mm_applied': round(E.FT.lowest_capz(q_g, T_cap_table) * 1000, 2),
                               'toward_palm_applied_mm': round(ph['inhand']['toward_palm_z_mm'] - raise_mm, 2)}
    e.begin('pregrasp')
    q_pre, err = p2lib.ik(CH, Tsh @ CH.fk(Qr[679, :6]), Qr[679, :6])
    teleport(E, q_pre); e.q_cmd = q_pre.copy()
    for _ in range(5): e.tick(q_pre, 0.0)
    e.end(err < 1e-4, f'arm placed at real frame 679 shifted by {np.round(Tsh[:3, 3] * 1000, 1).tolist()} mm, settled 0.5 s')
    e.begin('approach')
    qt, err = p2lib.ik(CH, Tsh @ CH.fk(Qr[726, :6]), Qr[726, :6]); e.replay(680, 727, qt)
    d_grasp = qt - Qr[726, :6]
    q_up, _ = p2lib.ik(CH, p2lib.trans([0, 0, E.TH['close_lift']]) @ CH.fk(qt), qt); d_up = q_up - Qr[726, :6]
    e.end(err < 1e-4, f'grasp target IK {err * 1000:.3f} mm')
    e.begin('close_and_lift')
    e.rel_close = np.linalg.inv(CH.fk(E.q_meas()[E.ARM])) @ E.cap_T(); g_prev = 0.0
    for i in range(727, 793):
        e.tick(Qr[i, :6] + d_grasp + min(1.0, (i - 727 + 1) / 10.0) * (d_up - d_grasp), 1.0)
        g = float(E.q_meas()[E.GI])
        if e.rel_stall is None and ((i >= 732 and abs(g - g_prev) < 1e-3) or i == 750):    # fingers stalled on the cap
            e.rel_stall = np.linalg.inv(CH.fk(E.q_meas()[E.ARM])) @ E.cap_T(); e.notes['fingers_stalled_frame'] = i
        g_prev = g
    e.notes['table_force_close_N'] = round(e.table_close, 2)
    rise = (E.cap_T()[2, 3] - T_cap_table[2, 3]) * 1000; g = float(E.q_meas()[E.GI])
    e.end(rise > 30, f'cap rise {rise:.1f} mm, finger {g:.3f}')
    e.begin('grip_gate')
    ok = rise > 30 and 0.2 < g < 0.78
    e.replay(793, 809, Qr[808, :6] + d_up)
    T_rel = np.linalg.inv(CH.fk(E.q_meas()[E.ARM])) @ E.cap_T()
    e.notes['inhand_after_pick_vs_nominal_capframe_mm_deg'] = p2lib.offset_capframe(E.T_REL_NOM, T_rel).round(2).tolist()
    e.notes['finger_after_pick'] = round(g, 4); e.rel_pick = T_rel
    e.end(ok, f'finger {g:.3f}, cap rise {rise:.1f} mm')
    if not ok:
        return 'grip_gate'
    for name, a0, b0 in (('grasp_home', 809, 858), ('carry', 858, 909)):
        e.begin(name); e.replay(a0, b0, Qr[b0 - 1, :6], every=sp); e.end(True, f'real joints replayed (every {sp})')
    e.begin('to_start')
    T_rel = np.linalg.inv(CH.fk(E.q_meas()[E.ARM])) @ E.cap_T()
    q_s, err = ik_continuation(E, start_target(E, ph['start']) @ np.linalg.inv(T_rel), Qr[1060, :6])
    lim = joint_limits(E); m = np.radians(2.0)
    if err > 1e-4 or np.any(q_s < lim[:, 0] + m) or np.any(q_s > lim[:, 1] - m):
        e.end(False, f'start IK: error {err * 1000:.3f} mm, joints {np.round(np.degrees(q_s), 1).tolist()} deg '
                     f'(limits - 2 deg)'); return 'start_ik'
    e.notes['start_q_dist_from_real_deg'] = round(float(np.degrees(np.abs(q_s - Qr[1060, :6]).max())), 2)
    e.replay(909, p2lib.REAL_FRAMES['align_move_end'] + 1, q_s, every=sp)
    for _ in range(3): e.tick(q_s)
    e.notes['start_true'] = start_error(E, E.cap_T())
    e.end(err < 1e-4, f'at the start: TRUE error {e.notes["start_true"]} (IK {err * 1000:.3f} mm)')
    return None
