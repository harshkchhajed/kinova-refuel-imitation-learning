"""Arm-driven insert with the held cap (review must-fixes 2 and 3).

1. Pick in sim with the real joint angles (pre-grasp 680, grasp 740, lift 775, carry 900), gripper closed toward
   0.80: finger readings vs the real 0.636 / 0.52 / 0.69-0.71, and the in-hand pose the grasp produced.
2. Insert: tip from 50 mm out to 62 mm in at ~3 mm/s along the port
   axis on a straight IK line on the port axis, gripper command held. --dy_mm offsets the line sideways so the
   cap hits the lock face.
   Logged: cap tip depth, tool progress vs command, push force along the port axis from the drive torques
   (tau = clip(K (q_t - q) - D dq, URDF effort), F = pinv(J^T) tau, J numeric from the URDF), the team's stall
   gate (1 s window, progress < 0.25 x commanded), finger trace, cap slip in the hand, penetration.
3. If the cap reached the floor: joint_6 +30 deg in 3 s (the real lock move), cap turn and penetration.

    ./run.sh push_check.py [--version v0_real] [--dy_mm 0]  -> out/<version>/push_report_dy<N>.json"""
import argparse, json, os
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
ap.add_argument('--dy_mm', type=float, default=0.0)
ap.add_argument('--speed', type=float, default=0.003)
ap.add_argument('--arm_damping', type=float, default=None)   # in-memory override (N m s/deg) for damping trials
ap.add_argument('--tag', default='')                            # report name suffix for trials
ap.add_argument('--lift_s', type=float, default=5.0)    # real: close_and_lift ~5 s (frames 750-800)
ap.add_argument('--carry_s', type=float, default=10.0)  # real: carry ~10 s (frames 809-908); 4 s made the cap slide 18 mm along the pads
args = ap.parse_args()
cfg = common.load_cfg(args.version)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg)

import omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
import fk as fkm

rc = cfg['robot']; dt = cfg['physics']['dt']
out_dir = os.path.join(common.OUT, args.version)
ctx = omni.usd.get_context(); ctx.open_stage(os.path.join(out_dir, 'refuel_scene.usd')); stage = ctx.get_stage()
# All colliders stay ON (box, panel, table, lock): the box front edge now sits at the entry-face plane (re-check 12-08).
if args.arm_damping is not None:
    for p_ in stage.Traverse():
        if p_.GetTypeName() == 'PhysicsRevoluteJoint' and p_.GetName() in rc['arm_joints']:
            UsdPhysics.DriveAPI.Get(p_, 'angular').GetDampingAttr().Set(float(args.arm_damping))
cap = SingleRigidPrim('/World/cap', name='cap')
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')
world.reset(); art.initialize(); cap.initialize()
names = list(art.dof_names); ARM = [names.index(n) for n in rc['arm_joints']]; GI = names.index(rc['gripper_joint'])
pv = art._articulation_view._physics_view; ee_i = art._articulation_view.get_link_index('end_effector_link')
F = fkm.FK(cfg['paths']['robot_urdf']); Q = np.load(os.path.join(common.HERE, 'real_ref', 'data.npz'))['qpos']
fkq = lambda q, l='tool_frame': F.link(l, dict(zip(rc['arm_joints'], q)))
T_rel = common.inhand_T_rel(cfg, F, Q, 'held')
body = common.cap_body_points(cfg)
P = np.array(cfg['dock']['port_entry']); U = R.from_euler('z', cfg['dock'].get('yaw_deg', 0), degrees=True).as_matrix() @ [1.0, 0, 0]
K = rc['arm_stiffness'] * 180 / np.pi; Dm = rc['arm_damping'] * 180 / np.pi; EFF = np.array(rc['arm_max_force'])


def ee_T():
    t = np.asarray(pv.get_link_transforms())[0, ee_i]; return common.T_from(t[:3], t[3:7], wxyz=False)


def cap_T(): return common.T_from(*cap.get_world_pose())


def jac(q):
    """6x6 numeric Jacobian of the tool frame (linear; angular as rotation vector), base frame."""
    T0 = fkq(q); Jm = np.zeros((6, 6)); h = 1e-6
    for i in range(6):
        dq = np.array(q, float); dq[i] += h; T1 = fkq(dq)
        Jm[:3, i] = (T1[:3, 3] - T0[:3, 3]) / h
        Jm[3:, i] = R.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec() / h
    return Jm


def target(q6, g):
    art.apply_action(ArticulationAction(joint_positions=np.r_[q6, g], joint_indices=np.r_[ARM, GI]))


rep = {'version': args.version, 'cfg_sha256': cfg['cfg_sha256'], 'dy_mm': args.dy_mm, 'lift_s': args.lift_s, 'carry_s': args.carry_s, 'arm_damping_override': args.arm_damping,
       'in_hand_offset_capframe_mm_deg': cfg['cap']['in_hand']['offset_capframe_mm_deg']}
# Pick in sim (as physics_check B): pre-grasp 680 -> grasp 740 -> close -> lift toward 775 -> carry pose 900.
# The in-hand pose the insert uses is the one the sim grasp produced (measured), compared with the nominal and the
# image fits of scene_cfg.yaml cap.in_hand.
gt = cfg['dataset']['gripper_closed_target']
def move(q_from, q_to, secs, g):
    n = int(secs / dt)
    for k in range(n):
        a = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / n); target((1 - a) * q_from + a * q_to, g); world.step(render=False)
q = np.zeros(len(names)); q[ARM] = Q[680, :6]
for n_, mm in rc['mimic'].items(): q[names.index(n_)] = -mm['offset']
art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(names))); target(Q[680, :6], 0.0)
for _ in range(int(0.5 / dt)): world.step(render=False)
move(Q[680, :6], Q[740, :6], 2.0, 0.0)
n = int(1.0 / dt)
for k in range(n): target(Q[740, :6], gt * (k + 1) / n); world.step(render=False)
for _ in range(int(1.0 / dt)): world.step(render=False)
g_close = float(art.get_joint_positions()[GI])
move(Q[740, :6], Q[775, :6], args.lift_s, gt)
# carry via the real waypoints: grasp_home (frame 850) then carry (900). A direct 775 -> 900 joint line swept the
# hanging cap through the dock box once its colliders were on (cap knocked 14-27 mm in the hand, 12-08 re-check).
move(Q[775, :6], Q[850, :6], args.carry_s / 2, gt); move(Q[850, :6], Q[900, :6], args.carry_s / 2, gt)
for _ in range(int(1.0 / dt)): world.step(render=False)
qa = Q[900, :6]
T_rel_sim = np.linalg.inv(ee_T()) @ cap_T()
T_nom = common.inhand_T_rel(cfg, F, Q, 'nominal')
d_nom = np.linalg.inv(T_nom) @ T_rel_sim; d_fit = np.linalg.inv(T_rel) @ T_rel_sim
T_rel = T_rel_sim
rep['close_at_standoff'] = {'finger_after_close': round(g_close, 4), 'finger_at_carry': round(float(art.get_joint_positions()[GI]), 4),
                            'real': 'close 0.636, carry 0.52, insert 0.69-0.71 (empty close 0.707)',
                            'sim_inhand_vs_nominal_mm_deg': [round(float(np.linalg.norm(d_nom[:3, 3]) * 1000), 2), round(float(np.degrees(R.from_matrix(d_nom[:3, :3]).magnitude())), 2)],
                            'sim_inhand_vs_image_fit_mm_deg': [round(float(np.linalg.norm(d_fit[:3, 3]) * 1000), 2), round(float(np.degrees(R.from_matrix(d_fit[:3, :3]).magnitude())), 2)]}
rep['inhand_sim_T_rel'] = T_rel_sim.round(6).tolist()    # cap in end_effector_link after the sim pick (for scoring)
rel0 = T_rel_sim
print('[push] close', json.dumps(rep['close_at_standoff']), flush=True)
# insert path: the real joint path replayed through FK passes 3-7 mm off the port axis (the real insert closed the
# loop through the camera), so the sim path is a straight line ON the port axis (IK, URDF): cap axis = port axis,
# lug up the keyway, tip from 50 mm out to 62 mm in (2 mm past the floor = the team's overtravel), offset sideways
# by --dy_mm (world y) for the stall case.
def ik(T_des, q0):
    qq = np.array(q0, float)
    for _ in range(200):
        T = fkq(qq, 'end_effector_link')
        e = np.r_[T_des[:3, 3] - T[:3, 3], R.from_matrix(T_des[:3, :3] @ T[:3, :3].T).as_rotvec()]
        if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-5: break
        Jm = np.zeros((6, 6)); h = 1e-6
        for i in range(6):
            dq = qq.copy(); dq[i] += h; T1 = fkq(dq, 'end_effector_link')
            Jm[:3, i] = (T1[:3, 3] - T[:3, 3]) / h; Jm[3:, i] = R.from_matrix(T1[:3, :3] @ T[:3, :3].T).as_rotvec() / h
        qq += Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-6 * np.eye(6), e)
    return qq, float(np.linalg.norm(e[:3]))
cz = -U; cx = np.array([0, 0, -1.0]); R_cap = np.c_[cx, np.cross(cz, cx), cz]
off = np.array([0, args.dy_mm * 1e-3, 0])
depths = np.arange(-0.050, 0.0621, 0.001)
qpath = []; qq = qa.copy(); ik_err = 0.0
for d in depths:
    Tcap = np.eye(4); Tcap[:3, :3] = R_cap; Tcap[:3, 3] = P + d * U + off
    qq, e = ik(Tcap @ np.linalg.inv(T_rel), qq); qpath.append(qq.copy()); ik_err = max(ik_err, e)
qpath = np.array(qpath)
rep['path'] = {'ik_max_pos_err_mm': round(ik_err * 1000, 4), 'joint_change_deg_vs_real_carry': np.degrees(qpath[0] - qa).round(2).tolist()}
# move from the standoff joints to the path start first (3 s), re-grip check
N = int(3.0 / dt)
for k in range(N):
    a = (k + 1) / N; target((1 - a) * qa + a * qpath[0], gt); world.step(render=False)
for _ in range(int(0.5 / dt)): world.step(render=False)
rel0 = np.linalg.inv(ee_T()) @ cap_T()
alphas = np.linspace(0, 1, len(depths)); cmd_depth = depths
s_total = depths[-1] - depths[0]
n = int(abs(s_total) / args.speed / dt); win = int(1.0 / dt)
log = []; stall = None; g_tr = []
for k in range(n):
    a = (k + 1) / n; qt = np.array([np.interp(a, alphas, qpath[:, i]) for i in range(6)])
    target(qt, gt); world.step(render=False)
    js = art.get_joint_positions(); jv = art.get_joint_velocities()
    tau = np.clip(K * (qt - js[ARM]) - Dm * jv[ARM], -EFF, EFF)
    Fw = np.linalg.pinv(jac(js[ARM]).T) @ tau            # wrench the arm applies at the tool
    Tc = cap_T(); depth = float((Tc[:3, 3] - P) @ U)
    tool_depth = float((ee_T() @ np.linalg.inv(fkq(np.zeros(6), 'end_effector_link')) @ fkq(np.zeros(6)))[:3, 3] @ U)
    log.append((a, float(np.interp(a, alphas, cmd_depth)), depth, float(Fw[:3] @ U), tool_depth))
    g_tr.append(float(js[GI]))
    if k > win and (log[-1][4] - log[-1 - win][4]) < 0.25 * (log[-1][1] - log[-1 - win][1]) and log[-1][1] > log[0][1] + 0.02:
        stall = k; break
L = np.array(log); relE = np.linalg.inv(ee_T()) @ cap_T()
Tc = cap_T()
rep['insert'] = {'commanded_travel_mm': round(float(s_total * 1000), 1), 'speed_mm_s': args.speed * 1000,
                 'cap_tip_depth_mm_end': round(float(L[-1, 2] * 1000), 2),
                 'cap_off_axis_mm_end': round(float(np.linalg.norm(Tc[:3, 3] - P - L[-1, 2] * U) * 1000), 2),
                 'stalled': stall is not None, 'stall_time_s': None if stall is None else round(stall * dt, 2),
                 'push_force_N_end_1s_mean': round(float(L[-win:, 3].mean()), 2), 'push_force_N_max': round(float(L[:, 3].max()), 2),
                 'finger_min_max': [round(min(g_tr), 4), round(max(g_tr), 4)],
                 'cap_slip_in_hand_mm': round(float(np.linalg.norm(relE[:3, 3] - rel0[:3, 3]) * 1000), 2),
                 'penetration_mm': round(common.penetration(cfg, Tc, body) * 1000, 2)}
print('[push] insert', json.dumps(rep['insert']), flush=True)
if rep['insert']['cap_tip_depth_mm_end'] > 55 and args.dy_mm == 0:
    q6 = art.get_joint_positions()[ARM].copy(); Tb = cap_T(); n = int(3.0 / dt)
    for k in range(n + int(1.0 / dt)):
        qt = q6.copy(); qt[5] += np.radians(30.0) * min(1.0, (k + 1) / n); target(qt, gt); world.step(render=False)
    Te = cap_T(); turn = R.from_matrix(Tb[:3, :3].T @ Te[:3, :3]).as_rotvec()
    rep['lock_turn'] = {'joint_6_cmd_deg': 30.0, 'joint_6_reached_deg': round(float(np.degrees(art.get_joint_positions()[ARM][5] - q6[5])), 2),
                        'cap_turn_about_port_axis_deg': round(float(np.degrees(turn @ (Tb[:3, :3].T @ U))), 2),
                        'penetration_mm': round(common.penetration(cfg, Te, body) * 1000, 2)}
    print('[push] lock', json.dumps(rep['lock_turn']), flush=True)
json.dump(rep, open(os.path.join(out_dir, f'push_report_dy{int(args.dy_mm)}{args.tag}.json'), 'w'), indent=1)
app.close()
