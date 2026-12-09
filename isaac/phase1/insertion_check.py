"""Phase 1 ground-truth insertion test (review must-fix 1): the cap SDF against the lock triangle mesh.

The cap (dynamic, SDF collider, gravity off: the grip carries its weight) hangs on a compliant 'hand': a
kinematic driver body joined to the cap by a D6 joint with drives on all six axes [ASSUMED gains below]. The driver
starts with the cap tip 5 mm in front of the entry face, lug up the keyway, at a lateral offset (world y) or a tilt
(about world z, pivot at the tip), and moves along the port axis at 3 mm/s to 70 mm depth (floor at 60 mm).
Stall gate as the team's insert: over the last 1 s the cap advanced less than 0.25 x the commanded advance.
On axis, after the floor: twist the driver +30 deg and -30 deg about the port axis (bayonet groove).
Logged per case: depth reached, stall, push force (axial drive stretch x stiffness), tip lateral / tilt,
max penetration of the cap body into the lock wall (CAD geometry, cap vertices in the lock frame).

    ./run.sh insertion_check.py [--version v0_real] [--cases all|axis]  -> out/<version>/insertion_report.json"""
import argparse, json, os, time
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
ap.add_argument('--cases', default='all')
ap.add_argument('--speed', type=float, default=0.003)
ap.add_argument('--start_out', type=float, default=0.005)
ap.add_argument('--lat_list', default='')   # e.g. '5,-10' (mm): only these lateral cases (on top of the axis case)
ap.add_argument('--cap_collision', default='asbuilt')    # or convexDecomposition / sdf (in-memory override)
ap.add_argument('--lock_collision', default='asbuilt')   # or sdf (static SDF from the refined lock mesh)
args = ap.parse_args()
cfg = common.load_cfg(args.version)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg)

import omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim

HAND = {  # [ASSUMED] compliant grip + arm, per axis in the cap frame (z = cap axis)
    'lin_k': 1500.0, 'lin_d': 30.0, 'axial_k': 3000.0, 'axial_d': 40.0, 'max_force': 30.0,
    'ang_k_per_deg': 0.05, 'ang_d_per_deg': 0.002, 'twist_k_per_deg': 0.2, 'max_torque': 2.0}

out_dir = os.path.join(common.OUT, args.version)
ctx = omni.usd.get_context()
ctx.open_stage(os.path.join(out_dir, 'refuel_scene.usd'))
stage = ctx.get_stage()
dt = cfg['physics']['dt']
PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/World/cap')).CreateDisableGravityAttr(True)
# All colliders stay ON (box, panel, table, lock): the box front edge now sits at the entry-face plane (re-check 12-08).
if args.cap_collision != 'asbuilt':
    cp = stage.GetPrimAtPath('/World/cap/collision')
    UsdPhysics.MeshCollisionAPI(cp).GetApproximationAttr().Set(args.cap_collision)
    if args.cap_collision == 'convexDecomposition':
        cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(cp)
        cd.CreateMaxConvexHullsAttr(128); cd.CreateVoxelResolutionAttr(2000000); cd.CreateShrinkWrapAttr(True)
        cd.CreateErrorPercentageAttr(1.0); cd.CreateHullVertexLimitAttr(64)
if args.lock_collision != 'asbuilt':
    lp_ = stage.GetPrimAtPath('/World/dock/lock/mesh')
    UsdPhysics.MeshCollisionAPI(lp_).GetApproximationAttr().Set(args.lock_collision)
    if args.lock_collision == 'sdf':
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(lp_).CreateSdfResolutionAttr(512)
drv = UsdGeom.Xform.Define(stage, '/World/ins_driver')
drv.AddTranslateOp().Set(Gf.Vec3d(0.3, 0.3, 0.3)); drv.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
UsdPhysics.RigidBodyAPI.Apply(drv.GetPrim()).CreateKinematicEnabledAttr(True)
UsdPhysics.MassAPI.Apply(drv.GetPrim()).CreateMassAttr(1.0)
j = UsdPhysics.Joint.Define(stage, '/World/ins_joint')
j.CreateBody0Rel().SetTargets(['/World/ins_driver']); j.CreateBody1Rel().SetTargets(['/World/cap'])
for ax in ['transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ']:
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), ax)
    if ax.startswith('trans'):
        d.CreateStiffnessAttr(HAND['axial_k'] if ax == 'transZ' else HAND['lin_k'])
        d.CreateDampingAttr(HAND['axial_d'] if ax == 'transZ' else HAND['lin_d']); d.CreateMaxForceAttr(HAND['max_force'])
    else:
        d.CreateStiffnessAttr(HAND['twist_k_per_deg'] if ax == 'rotZ' else HAND['ang_k_per_deg'])
        d.CreateDampingAttr(HAND['ang_d_per_deg']); d.CreateMaxForceAttr(HAND['max_torque'])
    d.CreateTargetPositionAttr(0.0)
j.CreateExcludeFromArticulationAttr(True)

world = common.make_world(cfg)
cap = SingleRigidPrim('/World/cap', name='cap')
driver = SingleRigidPrim('/World/ins_driver', name='driver')
art = SingleArticulation(prim_path=cfg['robot']['articulation_root'], name='gen3')
world.reset(); cap.initialize(); driver.initialize(); art.initialize()

dc = cfg['dock']
P = np.array(dc['port_entry'], float)
Rd = R.from_euler('z', dc.get('yaw_deg', 0.0), degrees=True).as_matrix()
u_in = Rd @ np.array([1.0, 0, 0])                         # into the dock
R_lock = Rd @ np.array(dc['lock_rot_cols'], float).T
# cap orientation in the port: cap +z (tip -> head) = -u_in, lug (cap -x) = up (keyway), cap y = z x x
cz = -u_in; cx = np.array([0, 0, -1.0]); cy = np.cross(cz, cx)
R_cap0 = np.c_[cx, cy, cz]
cv = np.array([[float(x) * 1e-3 for x in l.split()[1:4]] for l in open(os.path.join(common.HERE, cfg['cap']['obj'])) if l.startswith('v ')])
rc_ = np.hypot(cv[:, 0], cv[:, 1])
_t, _z = np.meshgrid(np.radians(np.arange(0, 360, 3)), np.arange(0.010, 0.1401, 0.002))
body = np.c_[0.030 * np.cos(_t).ravel(), 0.030 * np.sin(_t).ravel(), _z.ravel()]   # body cylinder r 30 mm, z 10-140 mm
BORE = 0.0324


def penetration(Tc):
    """Max depth (m) of cap-body points inside the lock wall or floor (lock CAD: bore r 32.4 mm beyond the 2.5 mm
    fillet, floor at 60 mm)."""
    pw = body @ Tc[:3, :3].T + Tc[:3, 3]
    pl = (pw - P) @ R_lock                                # lock frame: z out of the bore (0 = entry face)
    r = np.hypot(pl[:, 0], pl[:, 1]); z = pl[:, 2]
    wall = (z < -0.0025) & (z > -0.060)
    pen = np.where(wall, r - BORE, 0.0)
    pen = np.maximum(pen, np.where((z <= -0.060) & (r < BORE), -0.060 - z, 0.0))
    return float(max(pen.max(), 0.0))


def H(p, q_wxyz):
    T = np.eye(4); T[:3, :3] = R.from_quat(np.r_[q_wxyz[1:], q_wxyz[0]]).as_matrix(); T[:3, 3] = p; return T


def put(body_prim, T):
    q = R.from_matrix(T[:3, :3]).as_quat()
    body_prim.set_world_pose(T[:3, 3], np.r_[q[3], q[:3]])


def run_case(lat, tilt_deg, twist=False):
    Rt = R.from_euler('z', tilt_deg, degrees=True).as_matrix()
    tip0 = P - args.start_out * u_in + np.array([0, lat, 0])
    T0 = np.eye(4); T0[:3, :3] = Rt @ R_cap0; T0[:3, 3] = tip0           # cap origin = tip centre
    put(cap, T0); put(driver, T0)
    cap.set_linear_velocity(np.zeros(3)); cap.set_angular_velocity(np.zeros(3))
    for _ in range(10): world.step(render=False)
    travel = 0.070 + args.start_out; n = int(travel / args.speed / dt); win = int(1.0 / dt)
    log = []; stall_at = None; t0 = time.time()
    for k in range(n):
        Tdr = T0.copy(); Tdr[:3, 3] = tip0 + u_in * args.speed * dt * (k + 1)
        put(driver, Tdr); world.step(render=False)
        Tc = H(*cap.get_world_pose())
        depth = float((Tc[:3, 3] - P) @ u_in); cmd = float((Tdr[:3, 3] - P) @ u_in)
        lat_v = Tc[:3, 3] - P - depth * u_in
        tilt = float(np.degrees(np.arccos(np.clip(-Tc[:3, 2] @ u_in, -1, 1))))
        log.append((depth, cmd, float(np.linalg.norm(lat_v)), tilt, HAND['axial_k'] * max(cmd - depth, 0.0)))
        if k % 30 == 0: log[-1] = log[-1] + (penetration(Tc),)
        if k > win and cmd > -0.003 and (log[-1][0] - log[-1 - win][0]) < 0.25 * (log[-1][1] - log[-1 - win][1]):
            stall_at = k; break
    L = np.array([l[:5] for l in log]); pens = [l[5] for l in log if len(l) > 5]
    deep = L[:, 0] > 0.005
    res = {'lateral_mm': lat * 1000, 'tilt_deg': tilt_deg, 'depth_mm': round(float(L[-1, 0]) * 1000, 2),
           'stalled': stall_at is not None, 'stall_time_s': None if stall_at is None else round(stall_at * dt, 2),
           'push_force_N_end': round(float(L[-1, 4]), 2), 'push_force_N_max': round(float(L[:, 4].max()), 2),
           'tip_lateral_mm_max_in_bore': round(float(L[deep, 2].max() * 1000), 2) if deep.any() else None,
           'tip_lateral_mm_end': round(float(L[-1, 2]) * 1000, 2), 'tilt_deg_end': round(float(L[-1, 3]), 2),
           'penetration_mm_max': round(max(pens + [0.0]) * 1000, 2), 'wall_s': round(time.time() - t0, 1)}
    res['trace_every_1s_depth_cmd_lat_tilt'] = [[round(x * 1000, 1) if i < 3 else round(x, 1) for i, x in enumerate(l[:4])] for l in log[::int(1.0 / dt)]]
    Te = H(*cap.get_world_pose())
    res['cap_pose_end'] = {'T': Te.round(6).tolist()}
    res['outcome'] = 'FULL (floor)' if res['depth_mm'] >= 58.0 else ('JAM' if res['stalled'] else 'INCOMPLETE')
    if twist and res['outcome'].startswith('FULL'):
        Tc = H(*cap.get_world_pose()); base = T0.copy(); base[:3, 3] = P + u_in * (float((Tc[:3, 3] - P) @ u_in) + 0.002)
        res['twist'] = {}
        for sgn in (+1, -1):
            nt = int(3.0 / dt); ang = []
            for k in range(nt + int(1.0 / dt)):
                a = sgn * 30.0 * min(1.0, (k + 1) / nt)
                Td = base.copy(); Td[:3, :3] = R.from_rotvec(np.radians(a) * u_in).as_matrix() @ base[:3, :3]
                put(driver, Td); world.step(render=False)
            Tc = H(*cap.get_world_pose())
            rel = R.from_matrix(base[:3, :3].T @ Tc[:3, :3]).as_rotvec()
            res['twist'][f'{sgn * 30:+d}deg_cmd'] = {'cap_turned_deg': round(float(np.degrees(rel @ (base[:3, :3].T @ u_in))), 2),
                                                     'penetration_mm': round(penetration(Tc) * 1000, 2)}
            for k in range(int(2.0 / dt)):                 # back to 0
                put(driver, base); world.step(render=False)
    print('[ins]', json.dumps(res), flush=True)
    print('[ins-env]', json.dumps({'gpu_dynamics': bool(pctx.is_gpu_dynamics_enabled()), 'broadphase': str(pctx.get_broadphase_type())}), flush=True)
    return res


cases = [(0.0, 0.0)]
if args.lat_list:
    cases += [(float(x) * 1e-3, 0.0) for x in args.lat_list.split(',')]
elif args.cases == 'all':
    cases += [(s * d * 1e-3, 0.0) for d in (1, 2, 3, 5, 7, 10) for s in (1, -1)] + [(0.0, s * t) for t in (1, 2, 4) for s in (1, -1)]
pctx = world.get_physics_context()
rep = {'version': args.version, 'cfg_sha256': cfg['cfg_sha256'], 'hand': HAND, 'speed_mm_s': args.speed * 1000,
       'gpu_dynamics': bool(pctx.is_gpu_dynamics_enabled()), 'broadphase': str(pctx.get_broadphase_type()),
       'cap_collision_used': args.cap_collision if args.cap_collision != 'asbuilt' else cfg['cap']['collision'],
       'cap_collision': cfg['cap']['collision'], 'sdf_resolution': cfg['cap'].get('sdf_resolution'),
       'lock_collision': args.lock_collision if args.lock_collision != 'asbuilt' else dc['lock_collision'], 'cases': []}
for lat, tilt in cases:
    rep['cases'].append(run_case(lat, tilt, twist=(lat == 0 and tilt == 0)))
json.dump(rep, open(os.path.join(out_dir, f'insertion_report_cap-{rep["cap_collision_used"]}_lock-{rep["lock_collision"]}.json'), 'w'), indent=1)
app.close()
