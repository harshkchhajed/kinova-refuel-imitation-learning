"""Phase 1 render check: pose the sim robot at the recorded joint angles of real moments (real_team_001) and
render the wrist (D405 colour) and side (webcam) cameras, plus an overview.

    ./run.sh render_check.py [--version v0_real] [--moments search pregrasp standoff locked]
    -> out/<version>/render/<moment>_{wrist,side,overview}.png + render_report.json

Render only: the cap is made kinematic and non-colliding in memory (the saved USD is not changed); in 'held'
moments it is placed in the hand with the real grasp transform (cap pose at the real grasp frame vs FK)."""
import argparse, json, os
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
ap.add_argument('--moments', nargs='*', default=None)
ap.add_argument('--mode', default=None)      # override cfg render.mode (PathTracing / RaytracedLighting / RealTimePathTracing)
ap.add_argument('--denoise', type=int, default=None)
ap.add_argument('--inhand', default='held')   # held (cap.in_hand fit), nominal (FK at the grasp frame), sim (push_check pick)
args = ap.parse_args()
cfg = common.load_cfg(args.version)
if args.mode: cfg['render']['mode'] = args.mode
if args.denoise is not None: cfg['render']['denoise'] = bool(args.denoise)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg, 640, 480)

import omni.usd
import omni.replicator.core as rep
from pxr import UsdGeom, UsdPhysics, Gf
from PIL import Image
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
from isaacsim.core.utils.types import ArticulationAction
import fk as fkm

out_dir = os.path.join(common.OUT, args.version)
ctx = omni.usd.get_context()
ctx.open_stage(os.path.join(out_dir, 'refuel_scene.usd'))
stage = ctx.get_stage()
cap_prim = stage.GetPrimAtPath('/World/cap')
UsdPhysics.RigidBodyAPI(cap_prim).CreateKinematicEnabledAttr(True)
UsdPhysics.CollisionAPI(stage.GetPrimAtPath('/World/cap/collision')).CreateCollisionEnabledAttr(False)
# overview camera (render check only)
ov = UsdGeom.Camera.Define(stage, '/World/overview_cam')
ov.CreateFocalLengthAttr(1.0); ov.CreateHorizontalApertureAttr(1.6); ov.CreateVerticalApertureAttr(1.2)
ov.CreateClippingRangeAttr(Gf.Vec2f(0.05, 30))
eye, tgt = np.array([1.45, -1.25, 0.95]), np.array([0.40, -0.10, 0.15])
z = eye - tgt; z /= np.linalg.norm(z); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = eye
UsdGeom.Xformable(ov).AddTransformOp().Set(Gf.Matrix4d(*T.T.ravel().tolist()))

rc = cfg['robot']
ee_path = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == 'end_effector_link'][0]
# render products and the cap handle BEFORE the physics views exist (stage edits after world.reset() invalidated
# the articulation view on the first try)
cams = {'wrist': ee_path + '/wrist_cam', 'side': '/World/side_cam', 'overview': '/World/overview_cam'}
res = {'wrist': (cfg['cameras']['wrist']['width'], cfg['cameras']['wrist']['height']),
       'side': (cfg['cameras']['side']['width'], cfg['cameras']['side']['height']), 'overview': (800, 600)}
anns = {}
for k, p in cams.items():
    rp = rep.create.render_product(p, res[k])
    a = rep.AnnotatorRegistry.get_annotator('rgb'); a.attach([rp]); anns[k] = a
cap_x = SingleXFormPrim('/World/cap')
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')
world.reset()
art.initialize()
names = list(art.dof_names)
pv = art._articulation_view._physics_view
ee_i = art._articulation_view.get_link_index('end_effector_link')


def ee_pose_sim():
    t = np.asarray(pv.get_link_transforms())[0, ee_i]      # x y z qx qy qz qw (world)
    T = np.eye(4); T[:3, :3] = R.from_quat(t[3:7]).as_matrix(); T[:3, 3] = t[:3]; return T

real = np.load(os.path.join(common.HERE, 'real_ref', 'data.npz'))
Q = real['qpos']
F = fkm.FK(cfg['paths']['robot_urdf'])


def full_q(q7):
    """7 recorded values (6 arm + gripper) -> all dofs incl. the URDF mimics."""
    q = np.zeros(len(names)); g = float(np.clip(q7[6], *rc['gripper_limits']))
    for i, n in enumerate(rc['arm_joints']): q[names.index(n)] = q7[i]
    q[names.index(rc['gripper_joint'])] = g
    for n, mm in rc['mimic'].items(): q[names.index(n)] = -(mm['gearing'] * g + mm['offset'])
    return q


def T_of(pos, quat_wxyz):
    T = np.eye(4); T[:3, :3] = R.from_quat(np.r_[quat_wxyz[1:], quat_wxyz[0]]).as_matrix(); T[:3, 3] = pos; return T


T_cap_table = T_of(*cap_x.get_world_pose())
if args.inhand == 'sim':     # the pose a physical sim pick produced (push_check.py, dy 0)
    T_rel = np.array(json.load(open(os.path.join(out_dir, 'push_report_dy0.json')))['inhand_sim_T_rel'])
else:
    T_rel = common.inhand_T_rel(cfg, F, Q, args.inhand)   # cap in end_effector_link (scene_cfg.yaml cap.in_hand)
RDIR = 'render' if args.inhand == 'held' else f'render_inhand_{args.inhand}'
body = common.cap_body_points(cfg)
import cv2
rec = cfg['cameras']['wrist']['recorder']; out_wh = tuple(cfg['cameras']['wrist']['out_size'])
report = {'version': args.version, 'cfg_sha256': cfg['cfg_sha256'], 'inhand': args.inhand, 'dof_names': names,
          'render_mode': cfg['render']['mode'], 'recorder': rec, 'moments': {}}
os.makedirs(os.path.join(out_dir, RDIR), exist_ok=True)
moments = args.moments or list(cfg['moments'])
for m in moments:
    mc = cfg['moments'][m]
    q = full_q(Q[mc['frame']])
    T_ee_fk = F.link('end_effector_link', dict(zip(rc['arm_joints'], Q[mc['frame'], :6])))
    if mc['held']:
        Tc = T_ee_fk @ T_rel
    else:
        Tc = T_cap_table
    qc = R.from_matrix(Tc[:3, :3]).as_quat()
    for i in range(cfg['render']['warmup_frames']):
        art.set_joint_positions(q); art.set_joint_velocities(np.zeros_like(q))
        art.apply_action(ArticulationAction(joint_positions=q))
        cap_x.set_world_pose(Tc[:3, 3], np.r_[qc[3], qc[:3]])
        world.step(render=True)
    T_ee_sim = ee_pose_sim()
    q_sim = art.get_joint_positions()
    info = {'frame': mc['frame'], 'held': mc['held'], 'q_rec_deg': np.degrees(Q[mc['frame'], :6]).round(2).tolist(),
            'gripper': float(Q[mc['frame'], 6]),
            'q_err_deg_max': float(np.degrees(np.abs(q_sim - q)[:6]).max()),
            'ee_sim_vs_urdf_fk_mm': float(np.linalg.norm(T_ee_sim[:3, 3] - T_ee_fk[:3, 3]) * 1000),
            'ee_sim_vs_urdf_fk_deg': float(np.degrees(R.from_matrix(T_ee_sim[:3, :3].T @ T_ee_fk[:3, :3]).magnitude())),
            'cap_pos': Tc[:3, 3].round(4).tolist(),
            'cap_lock_penetration_mm': round(common.penetration(cfg, Tc, body) * 1000, 2)}
    for k, a in anns.items():
        img = a.get_data()
        img = np.asarray(img)[:, :, :3] if img is not None and np.asarray(img).size else None
        if img is None:
            info[k] = 'NO DATA'; continue
        Image.fromarray(img).save(os.path.join(out_dir, RDIR, f'{m}_{k}.png'))
        if k in ('wrist', 'side'):   # exactly the real recorder: BGR, cv2.resize default (INTER_LINEAR), JPEG q90
            small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), out_wh, interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(out_dir, RDIR, f'{m}_{k}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, int(rec['jpeg_quality'])])
        info[k] = {'mean_rgb': img.reshape(-1, 3).mean(0).round(1).tolist()}
    report['moments'][m] = info
    print('[render]', m, json.dumps(info), flush=True)
json.dump(report, open(os.path.join(out_dir, RDIR + '_report.json'), 'w'), indent=1)
print('[render] done', flush=True)
app.close()
