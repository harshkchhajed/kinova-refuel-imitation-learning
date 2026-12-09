"""Phase 1 physics check (ground truth poses, no cameras):
  A. 60 s idle: arm held at the real pre-grasp pose (frame 680), gripper open, cap standing on the table.
     -> cap drift / tilt / final speed, arm tracking error.
  B. grasp + lift: joint-space move to the real grasp pose (frame 740), close the gripper (one driven joint,
     URDF mimics), lift the tool 5 cm (joint interpolation toward the real lift pose, frame 775), hold 2 s.
     The lift target gets one correction for the drives' static error under load (tool rise measured, not FK).
     -> finger stall value (real: 0.555 at this grasp, 0.57-0.66 on the gate), mimic errors, cap rise vs tool rise,
        slip of the cap in the hand.

    ./run.sh physics_check.py [--version v0_real]   -> out/<version>/physics_report.json"""
import argparse, json, os
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
ap.add_argument('--idle_s', type=float, default=60.0)
ap.add_argument('--lift', type=float, default=0.05)
args = ap.parse_args()
cfg = common.load_cfg(args.version)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg)

import omni.usd
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
import fk as fkm

out_dir = os.path.join(common.OUT, args.version)
ctx = omni.usd.get_context()
ctx.open_stage(os.path.join(out_dir, 'refuel_scene.usd'))
rc = cfg['robot']
dt = cfg['physics']['dt']
cap = SingleRigidPrim('/World/cap', name='cap')
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')
world.reset()
art.initialize(); cap.initialize()
names = list(art.dof_names)
pv = art._articulation_view._physics_view
ee_i = art._articulation_view.get_link_index('end_effector_link')
F = fkm.FK(cfg['paths']['robot_urdf'])
Q = np.load(os.path.join(common.HERE, 'real_ref', 'data.npz'))['qpos']
ARM = [names.index(n) for n in rc['arm_joints']]
GI = names.index(rc['gripper_joint'])
q0 = np.zeros(6)
T_ee_tool = np.linalg.inv(F.link('end_effector_link', dict(zip(rc['arm_joints'], q0)))) @ \
    F.link('tool_frame', dict(zip(rc['arm_joints'], q0)))


def H(p, q_xyzw):
    T = np.eye(4); T[:3, :3] = R.from_quat(q_xyzw).as_matrix(); T[:3, 3] = p; return T


def tool_T():
    t = np.asarray(pv.get_link_transforms())[0, ee_i]
    return H(t[:3], t[3:7]) @ T_ee_tool


def cap_T():
    p, q = cap.get_world_pose()                  # wxyz
    return H(np.asarray(p), np.r_[q[1:], q[0]])


def tilt_deg(T):
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))


def full(arm, g):
    q = np.zeros(len(names)); q[ARM] = arm; q[GI] = g
    for n, mm in rc['mimic'].items(): q[names.index(n)] = -(mm['gearing'] * g + mm['offset'])
    return q


def target(arm, g):
    art.apply_action(ArticulationAction(joint_positions=np.r_[arm, g], joint_indices=np.r_[ARM, GI]))


def steps(n):
    for _ in range(n): world.step(render=False)


rep = {'version': args.version, 'cfg_sha256': cfg['cfg_sha256'], 'dt': dt, 'dof_names': names}
# ---------------------------------------------------------------- A. idle
q_pre = Q[680, :6]
art.set_joint_positions(full(q_pre, 0.0)); art.set_joint_velocities(np.zeros(len(names)))
target(q_pre, 0.0)
C0 = cap_T()
n = int(round(args.idle_s / dt)); log = []
for k in range(n):
    world.step(render=False)
    if k % int(0.5 / dt) == 0 or k == n - 1:
        C = cap_T(); q = art.get_joint_positions()
        log.append((k * dt, C[:3, 3].copy(), tilt_deg(C), np.degrees(np.abs(q[ARM] - q_pre)).max()))
C1 = [l for l in log if l[0] >= 1.0][0]
CE = log[-1]
p_a = cap_T()[:3, 3]; world.step(render=False)
v = (cap_T()[:3, 3] - p_a) / dt                  # finite difference (the rigid-prim velocity read-out was not trusted)
rep['idle'] = {
    'seconds': args.idle_s,
    'cap_settle_mm_first_1s': float(np.linalg.norm(C1[1] - C0[:3, 3]) * 1000),
    'cap_drift_mm_1s_to_end': float(np.linalg.norm(CE[1] - C1[1]) * 1000),
    'cap_drift_xy_mm_total': float(np.linalg.norm(CE[1][:2] - C0[:2, 3]) * 1000),
    'cap_tilt_deg_max': float(max(l[2] for l in log)),
    'cap_tilt_deg_end': float(CE[2]),
    'cap_speed_end_mm_s': float(np.linalg.norm(v) * 1000),
    'arm_err_deg_max': float(max(l[3] for l in log)),
    'arm_err_deg_end': float(CE[3]),
    'pass': bool(np.linalg.norm(CE[1] - C1[1]) < 0.001 and max(l[2] for l in log) < 1.0 and max(l[3] for l in log) < 0.5)}
print('[phys] idle', json.dumps(rep['idle']), flush=True)

# ---------------------------------------------------------------- B. grasp + lift
q_g = Q[740, :6]
Cb = cap_T()
N = int(2.0 / dt)
for k in range(N):
    a = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / N)
    target((1 - a) * q_pre + a * q_g, 0.0); world.step(render=False)
steps(int(0.5 / dt))
Ca = cap_T()
rep['approach'] = {'cap_pushed_mm': float(np.linalg.norm(Ca[:3, 3] - Cb[:3, 3]) * 1000),
                   'cap_tilt_deg': tilt_deg(Ca),
                   'tool_in_cap_frame_mm': ((np.linalg.inv(Ca) @ tool_T())[:3, 3] * 1000).round(1).tolist()}
g_t = rc['gripper_closed_target']
N = int(1.0 / dt); gl = []
for k in range(N):
    target(q_g, g_t * (k + 1) / N); world.step(render=False)
for k in range(int(1.5 / dt)):
    world.step(render=False)
    gl.append(art.get_joint_positions()[GI])
q = art.get_joint_positions()
g = q[GI]
mim = {n: float(q[names.index(n)] - (-(mm['gearing'] * g + mm['offset']))) for n, mm in rc['mimic'].items()}
Cc, Tc = cap_T(), tool_T()
rel0 = np.linalg.inv(Tc) @ Cc
rep['close'] = {'finger_stall': float(g), 'finger_last_0.5s_range': float(np.ptp(gl[-int(0.5 / dt):])),
                'mimic_err_rad': mim, 'cap_moved_mm_by_close': float(np.linalg.norm(Cc[:3, 3] - Ca[:3, 3]) * 1000),
                'real_ref': 'real_team_001 finger 0.555 at frame 800 (held), gate window 0.50-0.665, empty close ~0.707'}
# lift target: joint interpolation q740 -> q775 until the URDF tool z rises args.lift
q_l_real = Q[775, :6]
z = lambda qq: F.link('tool_frame', dict(zip(rc['arm_joints'], qq)))[2, 3]
alphas = np.linspace(0, 1, 401)
dz = np.array([z((1 - a) * q_g + a * q_l_real) - z(q_g) for a in alphas])
a_l = float(alphas[np.argmax(dz >= args.lift)]) if dz.max() >= args.lift else 1.0
q_l = (1 - a_l) * q_g + a_l * q_l_real
Tt0 = tool_T()
N = int(1.5 / dt)
for k in range(N):
    a = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / N)
    target((1 - a) * q_g + a * q_l, g_t); world.step(render=False)
steps(int(0.5 / dt))
short = args.lift - (tool_T()[2, 3] - Tt0[2, 3])       # one correction for the drive's static error under load
if short > 0.001:
    a_l = float(alphas[np.argmax(dz >= args.lift + short)]) if dz.max() >= args.lift + short else 1.0
    q_l2 = (1 - a_l) * q_g + a_l * q_l_real
    for k in range(N // 2):
        a = (k + 1) / (N // 2)
        target((1 - a) * q_l + a * q_l2, g_t); world.step(render=False)
    q_l = q_l2
hold = []
for k in range(int(2.0 / dt)):
    world.step(render=False)
    hold.append((cap_T()[:3, 3], tool_T()[:3, 3], art.get_joint_positions()[ARM]))
Ce, Te = cap_T(), tool_T()
last = int(0.5 / dt)
cz = np.array([h[0] for h in hold]); tz = np.array([h[1] for h in hold]); qa = np.array([h[2] for h in hold])
rel1 = np.linalg.inv(Te) @ Ce
dR = R.from_matrix(rel0[:3, :3].T @ rel1[:3, :3]).magnitude()
tool_rise, cap_rise = (Te[2, 3] - Tt0[2, 3]), (Ce[2, 3] - Cc[2, 3])
rep['lift'] = {'lift_alpha_toward_real_lift_pose': a_l, 'tool_rise_mm': float(tool_rise * 1000),
               'cap_rise_mm': float(cap_rise * 1000), 'slip_along_z_mm': float((tool_rise - cap_rise) * 1000),
               'cap_in_hand_shift_mm': float(np.linalg.norm(rel1[:3, 3] - rel0[:3, 3]) * 1000),
               'cap_in_hand_rot_deg': float(np.degrees(dR)), 'cap_tilt_deg': tilt_deg(Ce),
               'finger_after_lift': float(art.get_joint_positions()[GI]),
               'cap_speed_end_mm_s': float(np.linalg.norm(cz[-1] - cz[-2]) / dt * 1000),
               'cap_pos_range_last_0.5s_mm': float(np.ptp(cz[-last:], axis=0).max() * 1000),
               'tool_pos_range_last_0.5s_mm': float(np.ptp(tz[-last:], axis=0).max() * 1000),
               'arm_err_deg_end': np.degrees(qa[-1] - q_l).round(3).tolist(),
               'tool_z_err_vs_urdf_mm': float((Te[2, 3] - F.link('tool_frame', dict(zip(rc['arm_joints'], q_l)))[2, 3]) * 1000)}
rep['lift']['pass'] = bool(cap_rise > args.lift - 0.003 and abs(tool_rise - cap_rise) < 0.003 and np.degrees(dR) < 3.0)
print('[phys] approach', json.dumps(rep['approach']), flush=True)
print('[phys] close', json.dumps(rep['close']), flush=True)
print('[phys] lift', json.dumps(rep['lift']), flush=True)
json.dump(rep, open(os.path.join(out_dir, 'physics_report.json'), 'w'), indent=1)
app.close()
