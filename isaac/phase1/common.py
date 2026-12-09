"""Shared helpers for phase1: config, guarded SimulationApp start (RTX 3090 only), camera maths."""
import os, sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')


def load_cfg(version=None):
    if version is not None:
        return load_cfg_version(version)
    with open(os.path.join(HERE, 'scene_cfg.yaml')) as f:
        return yaml.safe_load(f)


def start_app(cfg, width=1280, height=720):
    """SimulationApp on exactly one GPU, chosen by CUDA_VISIBLE_DEVICES (PCI order): 1 = RTX PRO 6000 (default since
    12-08 PM, the GUI stream is stopped), 2 = RTX 3090 (fallback; mandatory while a GUI runs on
    GPU 1). Anything else is refused.
    Two different GPU indices: the RTX renderer enumerates ALL Vulkan devices in PCI order (0 = 2080 Ti,
    1 = RTX PRO 6000, 2 = RTX 3090) and only accepts one with a matching visible CUDA device, so the renderer index
    = the PCI index; physics / CUDA see only that GPU as device 0. (active_gpu 0 with CUDA_VISIBLE_DEVICES=2 = the
    2080 Ti -> 'No device could be created', tested 12-08.)"""
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed = {'1': (1, 0), '2': (2, 0), '0,1': (1, 1)}     # -> (renderer Vulkan index, physics CUDA index)
    allowed['0'] = (0, 0)                                   # single-GPU machine (GPU=0)
    if vis is None and os.environ.get('ISAAC_GPU') == '1':  # all GPUs visible (like the GUI on GPU 1)
        allowed[None] = (1, 1)
    if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or vis not in allowed:
        sys.exit('refusing to start: export CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0|1|2|0,1, '
                 'or no CUDA_VISIBLE_DEVICES with ISAAC_GPU=1')
    from isaacsim import SimulationApp
    ag, pg = allowed[vis]
    exp = os.environ.get('ISAAC_EXPERIENCE')       # optional .kit experience (default: isaacsim.exp.base.python)
    kw = {'experience': exp} if exp else {}
    app = SimulationApp({'headless': True, 'active_gpu': ag, 'physics_gpu': pg, 'multi_gpu': False,
                         'width': width, 'height': height}, **kw)
    import carb
    s = carb.settings.get_settings()
    rc = cfg['render']
    s.set('/rtx/rendermode', rc['mode'])                    # RealTimePathTracing renders black on this server
    s.set('/rtx/pathtracing/spp', int(rc['spp_per_frame']))
    s.set('/rtx/pathtracing/totalSpp', int(rc['spp_per_frame']))
    s.set('/rtx/pathtracing/optixDenoiser/enabled', bool(rc['denoise']))
    s.set('/rtx/post/aa/op', 0)
    return app


def optical_in_link(cam):
    """4x4 end_effector_link -> colour optical frame (z fwd, x right, y down) from the cfg."""
    H = np.eye(4); H[:3, :3] = R.from_quat(cam['hand_eye_q_xyzw']).as_matrix(); H[:3, 3] = cam['hand_eye_t']
    if cam.get('hand_eye_perturb_rpy_deg'):      # calibration-error versions: extra rotation in camera_link
        H[:3, :3] = H[:3, :3] @ R.from_euler('xyz', cam['hand_eye_perturb_rpy_deg'], degrees=True).as_matrix()
    O = np.eye(4); O[:3, :3] = R.from_euler('xyz', np.radians(cam['link_to_optical_rpy_deg'])).as_matrix()
    C = np.eye(4)                                 # fitted correction in the optical frame (see scene_cfg.yaml)
    C[:3, :3] = R.from_euler('xyz', cam.get('optical_correction_rpy_deg', [0, 0, 0]), degrees=True).as_matrix()
    return H @ O @ C


OPT_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])   # optical (z fwd, y down) -> USD camera (-z fwd, y up)


def side_optical_in_base(cam):
    """4x4 base_link -> side camera optical frame from yaw/pitch (zero roll)."""
    yaw, pitch = np.radians(cam['yaw_deg']), np.radians(cam['pitch_deg'])
    look = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(look, [0, 0, 1.0]); right /= np.linalg.norm(right); down = np.cross(look, right)
    T = np.eye(4); T[:3, :3] = np.c_[right, down, look]; T[:3, 3] = cam['pos']
    return T


def usd_camera_attrs(cam):
    """Pinhole (fx, fy, centred principal point) -> USD focal length / apertures (same units)."""
    fl = 1.0
    return dict(focalLength=fl, horizontalAperture=cam['width'] * fl / cam['fx'],
                verticalAperture=cam['height'] * fl / cam['fy'], clippingRange=(cam['near'], cam['far']))


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_cfg_version(version):
    """v0_real = scene_cfg.yaml; any other version = scene_cfg.yaml deep-merged with versions/<version>.yaml
    (dicts merge key by key, lists and scalars replace)."""
    cfg = load_cfg()
    if version != 'v0_real':
        with open(os.path.join(HERE, 'versions', version + '.yaml')) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    cfg['version'] = version
    import hashlib, json
    cfg['cfg_sha256'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    # ${REFUEL_ASSETS} etc. in paths: expanded after the hash, so the hash does not depend on the local paths
    cfg['paths'] = {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in cfg['paths'].items()}
    return cfg


def seed_everything(seed):
    """Phase 1 is deterministic (no sampling); later phases draw every random choice from this seed."""
    import random
    random.seed(seed); np.random.seed(seed)
    return np.random.default_rng(seed)


def make_world(cfg, hz=None):
    """World on the CPU tensor pipeline; PhysX GPU dynamics (on the 3090) when physics.gpu_dynamics is set
    (needed for SDF contacts, see insertion_check)."""
    from isaacsim.core.api import World
    dt = 1.0 / hz if hz else cfg['physics']['dt']
    w = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
    pc = w.get_physics_context()
    if cfg['physics'].get('gpu_dynamics'):
        pc.enable_gpu_dynamics(True)
        pc.set_broadphase_type('GPU')
    return w


def T_from(p, q, wxyz=True):
    """position + quaternion (wxyz from isaacsim getters, else xyzw) -> 4x4."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    T = np.eye(4); T[:3, :3] = R.from_quat(np.r_[q[1:], q[0]] if wxyz else q).as_matrix(); T[:3, 3] = p
    return T


def cap_table_pose(cfg):
    cc = cfg['cap']
    T = np.eye(4); T[:3, :3] = R.from_euler('z', cc['tag_yaw_deg'] + cc['mesh_yaw_from_tag_deg'], degrees=True).as_matrix()
    T[:3, 3] = [cc['xy'][0], cc['xy'][1], cfg['table']['top_z']]
    return T


def inhand_T_rel(cfg, F, Q, which='held'):
    """Cap pose in end_effector_link. 'nominal' = real grasp (FK at the grasp frame, cap at its table pose);
    'held' = nominal x the fitted offset (cap.in_hand, tools/fit_inhand.py)."""
    ih = cfg['cap']['in_hand']
    T_ee = F.link('end_effector_link', dict(zip(cfg['robot']['arm_joints'], Q[ih['grasp_frame'], :6])))
    T = np.linalg.inv(T_ee) @ cap_table_pose(cfg)
    if which == 'held':
        o = ih['offset_capframe_mm_deg']           # applied in the CAP frame (T_nominal @ offset)
        D = np.eye(4); D[:3, :3] = R.from_rotvec(np.radians(o[3:])).as_matrix(); D[:3, 3] = np.asarray(o[:3]) * 1e-3
        T = T @ D
    return T


def cap_body_points(cfg):
    """Cap body-cylinder surface points (m, cap frame): z 10..140 mm, r <= 30.5 mm (no lug, no side arm)."""
    path = os.path.join(HERE, cfg['cap']['obj'])
    t, z = np.meshgrid(np.radians(np.arange(0, 360, 3)), np.arange(0.010, 0.1401, 0.002))   # analytic: the welded
    return np.c_[0.030 * np.cos(t).ravel(), 0.030 * np.sin(t).ravel(), z.ravel()]        # CAD mesh is too sparse


def penetration(cfg, T_cap, body):
    """Max depth (m) of cap-body points inside the lock wall (beyond the 2.5 mm entry fillet) or floor, from the
    lock CAD numbers in the cfg (bore radius, floor depth)."""
    dc = cfg['dock']
    P = np.array(dc['port_entry'], float)
    Rl = R.from_euler('z', dc.get('yaw_deg', 0.0), degrees=True).as_matrix() @ np.array(dc['lock_rot_cols'], float).T
    pl = (body @ T_cap[:3, :3].T + T_cap[:3, 3] - P) @ Rl
    r = np.hypot(pl[:, 0], pl[:, 1]); z = pl[:, 2]
    bore, floor = dc['bore_radius_wall'], dc['floor_depth']
    pen = np.where((z < -0.0025) & (z > -floor), r - bore, 0.0)
    pen = np.maximum(pen, np.where((z <= -floor) & (r < bore), -floor - z, 0.0))
    return float(max(pen.max(), 0.0))
