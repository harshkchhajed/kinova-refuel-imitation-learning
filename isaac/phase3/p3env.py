"""Phase 3 Isaac environment, shared by segment.py (recording), rollout.py (open-loop action replay) and the
benchmarks. Importing it parses the common flags (parse_known_args), starts Isaac Sim 6.2 and opens the v0_real scene.

The parts marked COPY expert.py are phase 2's expert.py (substep / tick / render_frame / rgb / cap_est and the scene
setup) with three changes: (1) a `recording` flag: setup ticks (the physical pick, the move to the start) run the
same physics and the same 0.1 s sim-time assert but write no frame and render nothing; (2) step timing uses a tick
counter (self.nt), not recorder frames; (3) record() applies the per-episode camera draw (delay 0-2 frames, Gaussian
noise, a JPEG round trip at q 70-95 before the recorder's own q 90 write) and stores the full joint vector in
_sim_truth for the replay renderer. Re-sync substep / tick / render_frame when phase 2 changes them (PHASE2_BASE.txt)."""
import argparse, json, os, time  # noqa: E401
from types import SimpleNamespace

import cv2
import numpy as np

import common, p2lib  # noqa: E401
from recorder import EpisodeRecorder

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seeds', type=int, nargs='+', default=[0])
ap.add_argument('--render', type=int, default=1)
ap.add_argument('--out', default=None)
ap.add_argument('--prefix', default='seg')
ap.add_argument('--mode', default='train', help='randomize.MODES')
ap.add_argument('--lagtest', action='store_true')
ap.add_argument('--tip_clearance_mm', type=float, default=2.0)
ap.add_argument('--max_frames', type=int, default=0, help='smoke runs: end the recorded segment after N frames')
ap.add_argument('--setup_speed', type=int, default=1, help='replay the real carry joints every Nth frame (1 = real speed)')
args, _rest = ap.parse_known_args()
cfg = common.load_cfg(args.version)
CFG_SHA = cfg['cfg_sha256']
app = common.start_app(cfg, 640, 480)

import omni.usd  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402
from pxr import PhysxSchema, Usd, UsdPhysics  # noqa: E402
from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
V = args.version; rc = cfg['robot']; dt = cfg['physics']['dt']; SUB = int(round(0.1 / dt))
usd_path = os.path.join(HERE, 'out', V, 'refuel_scene.usd')
OUT = args.out or os.path.join(HERE, 'out', V, 'episodes' if args.render else 'dev_episodes')
os.makedirs(OUT, exist_ok=True)
ctx = omni.usd.get_context(); ctx.open_stage(usd_path); stage = ctx.get_stage()
import scene_checks, seg_checks  # noqa: E401,E402
from look_apply import LookApplier  # noqa: E402
COLL_REF = scene_checks.colliders(Usd.Stage.Open(usd_path))

# ------------------------------------------------------------------ COPY expert.py: scene setup
anns = {}
ee_path = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == 'end_effector_link'
           and p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
if args.render:     # render products BEFORE world.reset() (phase 1 lesson)
    import omni.replicator.core as rep
    for k, p in {'wrist': ee_path + '/wrist_cam', 'ext': '/World/side_cam'}.items():
        c = cfg['cameras']['wrist' if k == 'wrist' else 'side']
        rp = rep.create.render_product(p, (c['width'], c['height']))
        a = rep.AnnotatorRegistry.get_annotator('rgb'); a.attach([rp]); anns[k] = a
n_awake = 0
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.RigidBodyAPI) and (str(p.GetPath()).startswith('/World/cap') or str(p.GetPath()).startswith(rc['prim'])):
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.0); n_awake += 1
PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(rc['articulation_root'])).CreateSleepThresholdAttr(0.0)
cap = SingleRigidPrim('/World/cap', name='cap')
ENV_FILTERS = ['/World/dock/lock/mesh', '/World/dock/box/geom', '/World/dock/panel/geom', '/World/table/geom']
ROBOT_LINKS = sorted(str(p.GetPath()) for p in stage.Traverse()
                     if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith(rc['articulation_root']))
FINGER = np.array([p.split('/')[-1] in rc['finger_links'] for p in ROBOT_LINKS])
FILTERS = ENV_FILTERS + ROBOT_LINKS
cap_contacts = RigidPrim('/World/cap', name='cap_contacts', contact_filter_prim_paths_expr=FILTERS, max_contact_count=4096)
LOOK = LookApplier(stage, cfg, HERE, ee_path)        # phase 3: runtime randomization targets (visual only)
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')


def init_views():
    global pv, ee_i
    art.initialize(); cap.initialize(); cap_contacts.initialize()
    pv = art._articulation_view._physics_view; ee_i = art._articulation_view.get_link_index('end_effector_link')


world.reset(); init_views()
names = list(art.dof_names); ARM = [names.index(n) for n in rc['arm_joints']]; GI = names.index(rc['gripper_joint'])
urdf = cfg['paths']['robot_urdf']
CH_EE = p2lib.Chain(urdf, 'end_effector_link'); CH_TOOL = p2lib.Chain(urdf, 'tool_frame')
REAL, REAL_META = p2lib.load_real(); Qr = REAL['qpos']
import fk as fkm  # noqa: E402
FT = p2lib.FingerTips(urdf, os.path.join(cfg['paths']['assets'], 'gen3_lite', 'meshes'))
T_REL_NOM = common.inhand_T_rel(cfg, fkm.FK(urdf), Qr, 'nominal')
P0, YAW0 = np.array(cfg['dock']['port_entry'], float), float(cfg['dock'].get('yaw_deg', 0.0))
P, U = p2lib.port_frame(cfg)
K = rc['arm_stiffness'] * 180 / np.pi; DMP = rc['arm_damping'] * 180 / np.pi; EFF = np.array(rc['arm_max_force'])
GT = cfg['dataset']['gripper_closed_target']; GCLIP = cfg['dataset']['gripper_obs_clip']
FLOOR = cfg['dock']['floor_depth']
TH = dict(align_mm=1.2, align_deg=0.6, push_N=25.0, slip_mm=2.0, face_mm=2.0, depth_mm=56.0, turn_deg=25.0,
          stop_N=12.0, floor_N=1.0, insert_effort_scale=0.3, close_lift=0.0015, grasp_mm=2.0, grasp_deg=3.0,
          close_table_N=30.0, close_mm=5.0, close_deg=5.0, speed=0.003, standoff=-0.050)


def ee_T():
    t = np.asarray(pv.get_link_transforms())[0, ee_i]; return common.T_from(t[:3], t[3:7], wxyz=False)


def cap_T(): return common.T_from(*cap.get_world_pose())


EST = {'T': np.eye(4), 'rng': None, 'sigma_mm': 0.3, 'sigma_deg': 0.1, 'key': None, 'N': np.eye(4)}


def cap_est():
    """TRUE cap pose x the per-episode bias x per-tick noise (phase 2 review: about 0.3 mm and 0.1 deg per frame on top
    of the bias, so the keying gate reads a noisy estimate). The noise is redrawn once per physics step count."""
    Tc = cap_T(); B = EST['T']; T = np.eye(4)
    if EST['rng'] is not None and EST['key'] != PHYS['n']:
        r = EST['rng']; N = np.eye(4); N[:3, :3] = R.from_rotvec(np.radians(r.normal(0, EST['sigma_deg'], 3))).as_matrix()
        N[:3, 3] = r.normal(0, EST['sigma_mm'], 3) * 1e-3; EST['N'], EST['key'] = N, PHYS['n']
    N = EST['N'] if EST['rng'] is not None else np.eye(4)
    T[:3, :3] = N[:3, :3] @ B[:3, :3] @ Tc[:3, :3]; T[:3, 3] = Tc[:3, 3] + B[:3, 3] + N[:3, 3]
    return T


def q_meas(): return np.asarray(art.get_joint_positions(), float)


N_RENDER = 3
PHASE_OF = dict(p2lib.STEP_PHASE, post_release='release')     # recorder phase of each expert step
PHYS = {'n': 0}
world.add_physics_callback('p3_count', lambda step: PHYS.__setitem__('n', PHYS['n'] + 1))


class MaxFrames(Exception): pass  # noqa: E701


def render_frame():
    for _ in range(N_RENDER):
        world.render()


def rgb(k):
    d = anns[k].get_data()
    d = np.asarray(d) if d is not None else None
    return d[:, :, :3].copy() if d is not None and d.size else None   # COPY: the annotator buffer is reused (independent review M2)


def settle_render(max_n=8, tol=2.0):
    """Frame-0 image after a jump (setup ticks or a new replay episode render nothing): render_frame() until two reads
    differ by < tol grey levels (40x30 INTER_AREA mean abs), at most max_n times. Returns the number of render_frame()
    calls (independent review phase 3 M1: one call left frame 0 4.7-57 grey levels off)."""
    def small():
        return cv2.resize(cv2.cvtColor(rgb('wrist'), cv2.COLOR_RGB2GRAY), (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)
    render_frame(); prev = small()
    for n in range(2, max_n + 1):
        render_frame(); cur = small()
        if float(np.abs(cur - prev).mean()) < tol:
            return n
        prev = cur
    return max_n


def set_port(Pn, yaw):
    """Episode port frame after the dock draw (cfg is updated too: p2lib.port_frame and the probe read it)."""
    global P, U
    cfg['dock']['port_entry'] = [float(x) for x in Pn]; cfg['dock']['yaw_deg'] = float(yaw)
    P, U = p2lib.port_frame(cfg); X.P, X.U = P, U


def degrade(img, cam, seed, k):
    """Camera draw on one image: Gaussian noise sigma, then a JPEG round trip at quality q (the recorder writes q 90)."""
    if cam is None or img is None:
        return img
    r = np.random.default_rng([int(seed), 3, int(k)])
    x = np.clip(img.astype(np.float32) + r.normal(0, cam['noise_sigma'], img.shape), 0, 255).astype(np.uint8)
    ok, b = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, int(cam['jpeg_q'])])
    return cv2.imdecode(b, cv2.IMREAD_UNCHANGED)


class Ep:
    """One episode. Ticks of 0.1 s sim time; while self.recording, one recorded frame per tick."""

    def __init__(self, seed, rec, cam=None):
        self.seed, self.rec, self.cam = seed, rec, cam
        self.q_cmd = Qr[0, :6].copy(); self.g_cmd = 0.0; self.g_tgt = 0.0; self.nt = 0; self.k0 = 0
        self.recording = False; self.prev = []
        self.step = 'setup'; self.t_start = self.t_last = world.current_time; self.n_last = PHYS['n']
        self.force_on = False; self.F_steps = []; self.F_tick = self.Fd_tick = (0.0, 0.0); self.F_peak = self.F_peak_mean = self.Fd_peak = 0.0
        self.rel0 = None; self.rel_pick = None; self.rel_close = None; self.face_lat = None; self.steps = []; self.notes = {}
        self.setup_steps = []
        self.win = {'close_centring': [0.0, 0.0, 0.0], 'lift_slip': [0.0, 0.0, 0.0], 'carry': [0.0, 0.0, 0.0],
                    'insert_lock': [0.0, 0.0, 0.0]}
        self.rel_stall = None; self.ext_F = None; self.F_steps_peak = {}; self.lock_lat_tick = 0.0; self.F_lat_tick = 0.0
        self.guard_N = None; self.frozen = None; self.froze = False; self.eff_scale = 1.0
        self.robot_contact = {'max_N': 0.0, 'link': None, 'step': None, 'frame': None}; self.table_close = 0.0
        self.support = []; self.cap_pos = []

    # -------------------------------------------------------------- COPY expert.py Ep.substep (k0 -> tick counter)
    def substep(self, qt, render):
        rate = GT / 1.0 if self.g_cmd > self.g_tgt / GT else 2 * GT
        self.g_tgt = float(np.clip(self.g_tgt + np.sign(self.g_cmd * GT - self.g_tgt) * rate * dt,
                                   min(self.g_tgt, self.g_cmd * GT), max(self.g_tgt, self.g_cmd * GT)))
        if self.frozen is not None:
            qt = self.frozen
        art.apply_action(ArticulationAction(joint_positions=np.r_[qt, self.g_tgt], joint_indices=np.r_[ARM, GI]))
        if self.ext_F is not None:                       # phase 3 retention test: external force on the cap (N, world)
            cap_contacts.apply_forces(np.asarray(self.ext_F, float)[None], is_global=True)
        world.step(render=render)
        Fm = np.asarray(cap_contacts.get_contact_force_matrix(dt=dt), float).reshape(-1, 3)
        rob = np.linalg.norm(Fm[len(ENV_FILTERS):], axis=1)
        nf = np.where(FINGER, 0.0, rob)
        self.F_steps.append(np.r_[Fm[:4].ravel(), nf.max(), rob[FINGER].max()])
        if nf.max() > self.robot_contact['max_N']:
            j = int(np.argmax(nf))
            self.robot_contact = {'max_N': round(float(nf.max()), 3), 'link': ROBOT_LINKS[j].split('/')[-1],
                                  'step': self.step, 'frame': self.rec.frames()}
        if self.step == 'close_and_lift' and self.nt - self.k0 < 23:
            self.table_close = max(self.table_close, float(Fm[3, 2]))
        push = float(-(Fm[:3].sum(0)) @ U)
        Fd = -(Fm[:3].sum(0)); lat = float(np.linalg.norm(Fd - (Fd @ U) * U))     # phase 3: lateral force on the cap
        Fl = Fm[0]; self.lock_lat_tick = max(self.lock_lat_tick, float(np.linalg.norm(Fl - (Fl @ U) * U)))
        js = q_meas()
        if self.guard_N is not None and push > self.guard_N and self.frozen is None:
            self.frozen = js[ARM].copy(); self.froze = True
        jv = np.asarray(art.get_joint_velocities(), float)
        tau = np.clip(K * (qt - js[ARM]) - DMP * jv[ARM], -EFF * self.eff_scale, EFF * self.eff_scale)
        return push, float((np.linalg.pinv(p2lib.jac(CH_TOOL, js[ARM]).T) @ tau)[:3] @ U), lat

    # -------------------------------------------------------------- COPY expert.py Ep.tick (+ recording flag)
    def tick(self, q_next, g_cmd=None):
        if g_cmd is not None:
            self.g_cmd = float(g_cmd)
        q0 = self.q_cmd.copy(); q_next = np.asarray(q_next, float); F = []; self.F_steps = []; self.froze = False
        self.lock_lat_tick = 0.0
        for s in range(SUB):
            a = (s + 1) / SUB
            F.append(self.substep((1 - a) * q0 + a * q_next, False))
        if args.render and self.recording:
            render_frame()
        dtf = world.current_time - self.t_last; self.t_last = world.current_time
        nst = PHYS['n'] - self.n_last; self.n_last = PHYS['n']
        if abs(dtf - SUB * dt) > 1e-6 or nst != SUB:
            raise RuntimeError(f'frame advanced {dtf:.6f} s of sim time and {nst} physics steps, expected '
                               f'{SUB * dt:.6f} s and {SUB}')
        if args.max_frames and self.rec.frames() >= args.max_frames:
            raise MaxFrames()
        self.q_cmd = self.frozen if self.frozen is not None else q_next; self.frozen = None; F = np.array(F)
        self.F_tick = (float(F[:, 0].mean()), float(F[:, 0].max()))
        self.Fd_tick = (float(F[:, 1].mean()), float(F[:, 1].max()))
        if self.force_on:
            self.F_peak = max(self.F_peak, self.F_tick[1]); self.F_peak_mean = max(self.F_peak_mean, self.F_tick[0])
            self.Fd_peak = max(self.Fd_peak, float(np.abs(F[:, 1]).max()))
            pk = self.F_steps_peak.setdefault(self.step, [0.0, 0.0])     # phase 3: |axial| and lateral, every step
            pk[0] = max(pk[0], float(np.abs(F[:, 0]).max())); pk[1] = max(pk[1], float(F[:, 2].max()))
        self.F_lat_tick = float(F[:, 2].max())
        self.nt += 1
        self.record() if self.recording else self.track()

    def track(self):
        """In-hand drift windows and the entry-face crossing (every tick, recorded or not). Returns (q, Tc, T_rel)."""
        q = q_meas(); Tc = cap_T(); T_rel = np.linalg.inv(CH_EE.fk(q[ARM])) @ Tc
        ref, w = None, None
        if self.rel0 is not None: ref, w = self.rel0, 'insert_lock'          # start (standoff) -> end of lock
        elif self.rel_pick is not None: ref, w = self.rel_pick, 'carry'       # grip gate -> start
        elif self.rel_stall is not None: ref, w = self.rel_stall, 'lift_slip'  # fingers stalled -> grip gate
        elif self.rel_close is not None: ref, w = self.rel_close, 'close_centring'   # close start -> fingers stalled
        if ref is not None and not (w == 'insert_lock' and self.step in ('release', 'post_release')):
            self.win[w] = [max(a, b) for a, b in zip(self.win[w], p2lib.inhand_drift(ref, T_rel))]
        depth, lat, tilt = p2lib.tip_metrics(Tc, P, U)
        if self.face_lat is None and self.step == 'insert' and depth >= 0:
            self.face_lat = lat * 1000
        return q, Tc, T_rel, (depth, lat, tilt)

    def record(self):
        q, Tc, T_rel, dlt = self.track(); Te = ee_T(); k = self.rec.frames()
        wr = ex = None
        if args.render:
            cur = {'wrist': rgb('wrist'), 'ext': rgb('ext')}
            dl = self.cam['delay_frames'] if self.cam else 0                      # delay 0-2 frames (review)
            hist = (self.prev or []) + [cur]; src = hist[max(0, len(hist) - 1 - dl)]
            wr, ex = degrade(src['wrist'], self.cam, self.seed, 2 * k), degrade(src['ext'], self.cam, self.seed, 2 * k + 1)
            self.prev = hist[-2:]
        truth = {'cap_T': Tc.ravel(), 'ee_T': Te.ravel(), 'F_push_mean_max': self.F_tick, 'F_drive_mean_max': self.Fd_tick,
                 'inhand_vs_nominal': p2lib.offset_capframe(T_REL_NOM, T_rel), 'depth_lat_tilt': list(dlt),
                 'gripper_target': self.g_tgt, 'q_full': q,
                 'F_contact_steps': np.array(self.F_steps) if self.F_steps else np.zeros((SUB, 14))}
        Fs = np.array(self.F_steps) if self.F_steps else np.zeros((SUB, 14))
        self.support.append(float(np.linalg.norm(Fs[:, :3], axis=1).mean())); self.cap_pos.append(Tc[:3, 3].copy())
        qp = np.r_[q[ARM], np.clip(q[GI], *GCLIP)]
        self.rec.add(world.current_time - self.t_start, world.current_time, qp, PHASE_OF.get(self.step, 'insert'),
                     self.q_cmd, self.g_cmd, wr, ex, truth)

    def begin(self, name):
        self.step = name; self.k0 = self.nt

    def end(self, ok, text):
        row = [self.step, bool(ok), round((self.nt - self.k0) / 10.0, 1), text]
        (self.steps if self.recording else self.setup_steps).append(row)
        print(f'[ep {self.seed}] {self.step}: {"OK" if ok else "FAIL"} {text}', flush=True)
        return ok

    def replay(self, a, b, q_end, w_end=None, g_cmd=None, every=1):
        for q in p2lib.residual_replay(Qr, a, b, self.q_cmd, q_end, w_end)[::-1][::every][::-1]:
            self.tick(q, g_cmd)

    def correct(self, T_cap_des, gain=0.7, max_step=None):
        """q_cmd += gain (IK(T_ee_des) - q_meas) on the ESTIMATED cap pose; max_step clamps the joint step (rad)."""
        q = q_meas()[ARM]; T_rel = np.linalg.inv(CH_EE.fk(q)) @ cap_est()
        q_des, _ = p2lib.ik(CH_EE, T_cap_des @ np.linalg.inv(T_rel), q)
        d = gain * (q_des - q)
        if max_step is not None and np.abs(d).max() > max_step:
            d *= max_step / np.abs(d).max()
        return self.q_cmd + d

    def cap_err(self, T_cap_des, true=False):
        Tc = cap_T() if true else cap_est(); _, lat, _ = p2lib.tip_metrics(Tc, P, U)
        e = p2lib.pose_err(T_cap_des, Tc)
        return lat * 1000, float(np.degrees(np.linalg.norm(e[3:]))), float(e[:3] @ U * 1000)


def set_arm_effort_scale(e, k):
    art._articulation_view.set_max_efforts(np.array([EFF * k]), joint_indices=np.array(ARM)); e.eff_scale = k


X = SimpleNamespace(cap_T=cap_T, cap_est=cap_est, q_meas=q_meas, P=P, U=U, TH=TH, FLOOR=FLOOR, ARM=ARM, CH_EE=CH_EE,
                    set_arm_effort_scale=set_arm_effort_scale)


PHYS_PRIMS = {'cap': '/World/PhysicsMaterials/cap', 'lock': '/World/PhysicsMaterials/lock',
              'finger': '/World/PhysicsMaterials/fingers'}
PHYS_BASE = {'cap': cfg['cap']['friction'], 'lock': cfg['dock']['friction'], 'finger': rc['finger_friction']}


def set_physics(phy):
    """Physics draw (randomize 'physics'; None = the scene_cfg values): cap mass, friction scales of the cap, lock and
    finger materials (static and dynamic), gripper effort cap. Before world.reset() (re-parsed on play)."""
    import randomize
    phy = dict(randomize.NOMINAL_PHYSICS, **(phy or {}))
    UsdPhysics.MassAPI(stage.GetPrimAtPath('/World/cap')).GetMassAttr().Set(float(phy['cap_mass_kg']))
    cfg['cap']['mass'] = float(phy['cap_mass_kg'])          # the lock-contact gate (0.3 m g) uses the drawn mass
    for k, path in PHYS_PRIMS.items():
        m = UsdPhysics.MaterialAPI(stage.GetPrimAtPath(path)); s = phy[f'{k}_friction_scale']
        m.GetStaticFrictionAttr().Set(float(PHYS_BASE[k][0] * s)); m.GetDynamicFrictionAttr().Set(float(PHYS_BASE[k][1] * s))
    return phy


def new_episode(rand):
    """Dock draw -> world.reset() -> C1 + moved-dock probe at the home pose -> look draw -> render warm-up.
    Returns the probe dict, or None if C1 / the probe fail (episode refused, as in phase 2)."""
    Pn, yaw = LOOK.set_dock(rand['phys']['dock']); set_port(Pn, yaw)
    phy = set_physics(rand['phys'].get('physics'))
    world.reset(); init_views()
    art._articulation_view.set_max_efforts(np.array([EFF]), joint_indices=np.array(ARM))
    art._articulation_view.set_max_efforts(np.array([[phy['gripper_effort_Nm']]]), joint_indices=np.array([GI]))
    q = np.zeros(len(names)); q[ARM] = Qr[0, :6]
    for n_, mm in rc['mimic'].items(): q[names.index(n_)] = -mm['offset']
    art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(names)))
    art.apply_action(ArticulationAction(joint_positions=np.r_[Qr[0, :6], 0.0], joint_indices=np.r_[ARM, GI]))
    for _ in range(int(0.5 / dt)): world.step(render=False)
    ok_c, bad_c, n_c = scene_checks.colliders_ok(stage, COLL_REF)
    if not ok_c:
        print(f'[ep {rand["seed"]}] REFUSED: colliders differ from the built USD: {bad_c}', flush=True); return None
    ok_p, probe = seg_checks.probe3(cfg, P, yaw)
    Fm = np.asarray(cap_contacts.get_contact_force_matrix(dt=dt), float).reshape(-1, 3)
    probe['cap_on_table_N'] = round(float(Fm[3, 2]), 3); probe['colliders_checked'] = n_c
    probe['port_entry'] = [round(float(x), 5) for x in P]; probe['yaw_deg'] = round(yaw, 3)
    print(f'[ep {rand["seed"]}] collider probe {json.dumps(probe, default=str)}', flush=True)
    if not ok_p:
        print(f'[ep {rand["seed"]}] REFUSED: collider probe differs from the moved-dock geometry', flush=True); return None
    LOOK.apply(rand['look'])
    for _ in range(cfg['render']['warmup_frames'] if args.render else 0): world.render()
    return probe


def lagtest():
    lag, dts = scene_checks.step_lagtest(art, world, names, ARM, GI, rgb, Qr, cfg['render']['warmup_frames'], SUB, render_frame)
    if lag != 0 or any(abs(x - SUB * dt) > 1e-6 for x in dts):
        raise RuntimeError(f'lag test failed: image lag {lag} frames (must be 0), sim dt per frame {dts} (must be {SUB * dt})')
    return lag, dts


def recorder(name, images=True):
    topics = {'wrist': ee_path + '/wrist_cam', 'ext': '/World/side_cam'} if (args.render and images) else {}
    return EpisodeRecorder(OUT, name, p2lib.PHASES, cfg['dataset']['rate_hz'], tuple(cfg['dataset']['image_size']),
                           topics, images=bool(args.render and images))


T0_WALL = time.time()
