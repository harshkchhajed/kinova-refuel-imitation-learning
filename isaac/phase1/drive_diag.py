"""Arm drive diagnostics (review must-fix 2). One variant per process: the variant edits the drives / solver / gravity
of the built v0 stage in memory, then the arm is held at the 4 real moments (gripper open, optional 0.1 kg payload
on the gripper) for 2 s each. Reports the static error per joint and the tool error vs URDF FK.

    ./run.sh drive_diag.py --name base --variant '{"stiffness": 5000, "damping": 500}'
    -> appends a line to out/v0_real/drive_diag.jsonl"""
import argparse, json, os
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--variant', default='{}')
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
args = ap.parse_args()
V = json.loads(args.variant)
cfg = common.load_cfg(args.version)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg)

import omni.usd
from pxr import PhysxSchema, Usd, UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
import fk as fkm

rc = cfg['robot']
ctx = omni.usd.get_context()
ctx.open_stage(os.path.join(common.OUT, args.version, 'refuel_scene.usd'))
stage = ctx.get_stage()
J = {p.GetName(): p for p in stage.Traverse() if p.GetTypeName() == 'PhysicsRevoluteJoint' and str(p.GetPath()).startswith(rc['prim'])}
URDF_EFFORT = [10, 14, 10, 7, 7, 7]
for i, n in enumerate(rc['arm_joints']):
    d = UsdPhysics.DriveAPI.Get(J[n], 'angular')
    if 'stiffness' in V: d.GetStiffnessAttr().Set(float(V['stiffness']))
    if 'damping' in V: d.GetDampingAttr().Set(float(V['damping']))
    if 'effort_scale' in V: d.GetMaxForceAttr().Set(float(URDF_EFFORT[i] * V['effort_scale']))
    if 'armature' in V: PhysxSchema.PhysxJointAPI.Apply(J[n]).CreateArmatureAttr(float(V['armature']))
    if 'joint_friction' in V: PhysxSchema.PhysxJointAPI.Apply(J[n]).CreateJointFrictionAttr(float(V['joint_friction']))
root = stage.GetPrimAtPath(rc['articulation_root'])
if 'pos_iters' in V: PhysxSchema.PhysxArticulationAPI(root).GetSolverPositionIterationCountAttr().Set(int(V['pos_iters']))
if 'vel_iters' in V: PhysxSchema.PhysxArticulationAPI(root).GetSolverVelocityIterationCountAttr().Set(int(V['vel_iters']))
links = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(rc['prim'])) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
if V.get('gravity_off'):
    for p in links.values(): PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
if V.get('payload'):
    m = UsdPhysics.MassAPI(links['gripper_base_link']); m.GetMassAttr().Set(float(m.GetMassAttr().Get() + V['payload']))
if V.get('mimic_off'):
    for n in rc['mimic']:
        stage.GetPrimAtPath(J[n].GetPath()).RemoveAPI(PhysxSchema.PhysxMimicJointAPI, UsdPhysics.Tokens.rotZ)
        d = UsdPhysics.DriveAPI.Get(J[n], 'angular'); d.GetStiffnessAttr().Set(20.0); d.GetDampingAttr().Set(2.0)
hz = V.get('hz', round(1 / cfg['physics']['dt']))
world = common.make_world(cfg, hz)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')
world.reset(); art.initialize()
names = list(art.dof_names)
ARM = [names.index(n) for n in rc['arm_joints']]; GI = names.index(rc['gripper_joint'])
pv = art._articulation_view._physics_view
ee_i = art._articulation_view.get_link_index('end_effector_link')
F = fkm.FK(cfg['paths']['robot_urdf'])
Q = np.load(os.path.join(common.HERE, 'real_ref', 'data.npz'))['qpos']
out = {'name': args.name, 'variant': V, 'hz': hz, 'moments': {}}
for m, mc in cfg['moments'].items():
    q6 = Q[mc['frame'], :6]
    q = np.zeros(len(names)); q[ARM] = q6
    for n, mm in rc['mimic'].items(): q[names.index(n)] = -mm['offset']
    art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(names)))
    art.apply_action(ArticulationAction(joint_positions=np.r_[q6, 0.0], joint_indices=np.r_[ARM, GI]))
    for _ in range(int(2.0 * hz)): world.step(render=False)
    qs = art.get_joint_positions()
    t = np.asarray(pv.get_link_transforms())[0, ee_i]
    T_fk = F.link('end_effector_link', dict(zip(rc['arm_joints'], q6)))
    eff = np.asarray(art.get_applied_joint_efforts())[ARM] if hasattr(art, 'get_applied_joint_efforts') else None
    out['moments'][m] = {'err_deg': np.degrees(qs[ARM] - q6).round(4).tolist(),
                         'ee_err_mm': round(float(np.linalg.norm(t[:3] - T_fk[:3, 3]) * 1000), 3),
                         'applied_effort': None if eff is None else np.round(eff, 3).tolist()}
out['max_err_deg'] = max(max(abs(x) for x in v['err_deg']) for v in out['moments'].values())
out['max_ee_err_mm'] = max(v['ee_err_mm'] for v in out['moments'].values())
print('[diag]', json.dumps(out), flush=True)
with open(os.path.join(common.OUT, args.version, 'drive_diag.jsonl'), 'a') as f:
    f.write(json.dumps(out) + '\n')
app.close()
