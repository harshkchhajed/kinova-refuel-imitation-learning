"""Phase 2: scripted expert (cap 1 -> dock 2) + recorder in the real ep_record layout, Isaac Sim 6.2.

    ./run.sh expert.py --version v0_real --seeds 0 1 2 ... [--render 1] [--out DIR]   (GPU=2 for images)

Step order and windows = real_team_001 (p2lib.REAL_STEPS): open_gripper, search, localize, servo, approach,
close_and_lift, grip_gate, grasp_home, carry, align, insert, lock, release, lock_home.
- Non-contact steps replay the real measured joints + a min-jerk residual onto a sim target (IK seeded from the
  real frame: real arm branch, real speeds and dwells; review C7, C8).
- Pick: the grasp is shifted per episode so the PICK produces the in-hand pose (scene_cfg cap.in_hand
  phase2_range_capframe_mm, cap frame: toward the palm +z, along the pad y); the realised pose is measured (C10).
- Pose estimate: the expert sees the cap through a fixed per-episode bias (lateral +-1 mm, axial +-0.5 mm, tilt and
  roll +-0.5 deg, seeded; labels.sim.est_bias), like the team's tag-based PBVS. Metrics and gates use the TRUE pose.
- align: closed loop on the measured joints and the ESTIMATED cap pose (joint-space integrator) until the estimate is
  <= 1.2 mm off the port axis and <= 0.6 deg from the target attitude, held 0.5 s (C2); the true error is logged.
- insert: keying gate on the estimate, then closed loop along the axis at 3 mm/s to the floor (the real insert goes to
  -60.3 mm); advance paused above 12 N true contact force; stop on floor contact (>= 1 N within 2 mm of the floor),
  hold at that depth; stall = 5 s without 1 mm of progress.
- lock: +30 deg about the port axis in 3.0 s (the real joint_6 move); release: open, back out 10 cm on the axis.
- Reject (C3): push > 25 N (true contact, every physics step), in-hand drift at the grasp point > 2 mm or > 3 deg
  (grip gate -> standoff, standoff -> end of lock), tip > 2 mm off axis at the entry face.
- Success (C4): on the CAP, depth >= 56 mm and turn >= 25 deg at the lock end, and still seated after release.
- C1: colliders of the live stage are compared with the built USD at the start and end; mismatch = not saved.
Sampling at 10 Hz in SIM time: 12 physics steps (render=False) per frame, then 3 world.render() calls for the images."""
import argparse, json, os, sys, time, traceback
import numpy as np
import common, p2lib  # noqa: E401
from recorder import EpisodeRecorder

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seeds', type=int, nargs='+', default=[0])
ap.add_argument('--render', type=int, default=1)
ap.add_argument('--out', default=None)
ap.add_argument('--prefix', default='isaac')
ap.add_argument('--extra_frames', type=int, default=100, help='max frames the align may run past the real window')
ap.add_argument('--lagtest', action='store_true')
ap.add_argument('--stop_after', default=None, help='end the episode after this step (dev)')
ap.add_argument('--tip_clearance_mm', type=float, default=None,
                help='raise the grasp until the closed fingertips (finger 0.70) are this far above the head block (cap z 140 mm)')
ap.add_argument('--max_frames', type=int, default=0, help='smoke runs: end each episode after N frames (saved as failed)')
ap.add_argument('--force_error', action='store_true', help='dev: raise inside the first episode (exit-code test)')
args = ap.parse_args()
cfg = common.load_cfg(args.version)
app = common.start_app(cfg, 640, 480)

import omni.usd
from pxr import PhysxSchema, Usd, UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction

V = args.version; rc = cfg['robot']; dt = cfg['physics']['dt']; SUB = int(round(0.1 / dt))   # 12 steps per frame
out_dir = os.path.join(common.OUT, V); usd_path = os.path.join(out_dir, 'refuel_scene.usd')
OUT = args.out or os.path.join(out_dir, 'episodes' if args.render else 'dev_episodes')
os.makedirs(OUT, exist_ok=True)
ctx = omni.usd.get_context(); ctx.open_stage(usd_path); stage = ctx.get_stage()
import contact_steps, scene_checks  # noqa: E401
COLL_REF = scene_checks.colliders(Usd.Stage.Open(usd_path))


anns = {}
ee_path = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == 'end_effector_link'
           and p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
if args.render:     # render products BEFORE world.reset() (phase 1 lesson)
    import omni.replicator.core as rep
    for k, p in {'wrist': ee_path + '/wrist_cam', 'ext': '/World/side_cam'}.items():
        c = cfg['cameras']['wrist' if k == 'wrist' else 'side']
        rp = rep.create.render_product(p, (c['width'], c['height']))
        a = rep.AnnotatorRegistry.get_annotator('rgb'); a.attach([rp]); anns[k] = a
# No sleeping (factory-session lesson 12-08: sleeping bodies give bit-identical poses and zero contact forces):
# sleepThreshold 0 on the cap and every robot link, articulation sleep 0. Runtime only, the USD file is unchanged.
n_awake = 0
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.RigidBodyAPI) and (str(p.GetPath()).startswith('/World/cap') or str(p.GetPath()).startswith(rc['prim'])):
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.0); n_awake += 1
PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(rc['articulation_root'])).CreateSleepThresholdAttr(0.0)
cap = SingleRigidPrim('/World/cap', name='cap')
# true contact forces on the cap (sensor convention: force ON the cap FROM each filter), created before world.reset()
ENV_FILTERS = ['/World/dock/lock/mesh', '/World/dock/box/geom', '/World/dock/panel/geom', '/World/table/geom']
# robot links (rigid bodies) as filters too: cap-robot contact outside the fingers is logged (dev4 carry check)
ROBOT_LINKS = sorted(str(p.GetPath()) for p in stage.Traverse()
                     if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith(rc['articulation_root']))
FINGER = np.array([p.split('/')[-1] in rc['finger_links'] for p in ROBOT_LINKS])
FILTERS = ENV_FILTERS + ROBOT_LINKS
cap_contacts = RigidPrim('/World/cap', name='cap_contacts', contact_filter_prim_paths_expr=FILTERS, max_contact_count=4096)
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')


def init_views():
    """(Re)create the physics views after every world.reset() (the reset rebuilds the simulation view)."""
    global pv, ee_i
    art.initialize(); cap.initialize(); cap_contacts.initialize()
    pv = art._articulation_view._physics_view; ee_i = art._articulation_view.get_link_index('end_effector_link')


world.reset(); init_views()
names = list(art.dof_names); ARM = [names.index(n) for n in rc['arm_joints']]; GI = names.index(rc['gripper_joint'])
urdf = cfg['paths']['robot_urdf']
CH_EE = p2lib.Chain(urdf, 'end_effector_link'); CH_TOOL = p2lib.Chain(urdf, 'tool_frame')
REAL, REAL_META = p2lib.load_real(); Qr = REAL['qpos']
import fk as fkm
FT = p2lib.FingerTips(urdf, os.path.join(cfg['paths']['assets'], 'gen3_lite', 'meshes'))
T_REL_NOM = common.inhand_T_rel(cfg, fkm.FK(urdf), Qr, 'nominal')     # cap in end_effector_link at the real grasp
P, U = p2lib.port_frame(cfg)
K = rc['arm_stiffness'] * 180 / np.pi; DMP = rc['arm_damping'] * 180 / np.pi; EFF = np.array(rc['arm_max_force'])
GT = cfg['dataset']['gripper_closed_target']; GCLIP = cfg['dataset']['gripper_obs_clip']
FLOOR = cfg['dock']['floor_depth']
TH = dict(align_mm=1.2, align_deg=0.6, push_N=25.0, slip_mm=2.0, face_mm=2.0, depth_mm=56.0, turn_deg=25.0,
          stop_N=12.0, floor_N=1.0, insert_effort_scale=0.3, close_lift=0.0015, grasp_mm=2.0, grasp_deg=3.0, close_table_N=30.0, close_mm=5.0, close_deg=5.0, speed=0.003, standoff=-0.050)


def ee_T():
    t = np.asarray(pv.get_link_transforms())[0, ee_i]; return common.T_from(t[:3], t[3:7], wxyz=False)


def cap_T(): return common.T_from(*cap.get_world_pose())


EST = {'T': np.eye(4)}      # per-episode pose-estimate bias (port frame), set in run_episode


def cap_est():
    """The cap pose the EXPERT uses (align, keying gate, insert line): the true pose with a fixed per-episode bias, like
    the team's tag-based PBVS estimate. Bias rotation acts about the cap tip, translation in the base frame. All
    metrics and gates (C3, C4, slip, success) stay on the TRUE pose (cap_T)."""
    Tc = cap_T(); B = EST['T']; T = np.eye(4)
    T[:3, :3] = B[:3, :3] @ Tc[:3, :3]; T[:3, 3] = Tc[:3, 3] + B[:3, 3]
    return T


def q_meas(): return np.asarray(art.get_joint_positions(), float)


N_RENDER = 3
PHYS = {'n': 0}            # physics step counter (callback): every frame must be exactly SUB steps
world.add_physics_callback('p2_count', lambda step: PHYS.__setitem__('n', PHYS['n'] + 1))


class MaxFrames(Exception): pass  # noqa: E701  (--max_frames reached, smoke runs)


def render_frame():
    """3 render-only updates after the frame's physics (annotator returns the frame from 2 calls earlier). world.render()
    steps no physics; world.step(render=True) stepped 0-2 per call (rec10: 11/frame, rec10b: 14). tools/render_probe.py"""
    for _ in range(N_RENDER):
        world.render()


def rgb(k):
    d = anns[k].get_data()
    d = np.asarray(d) if d is not None else None
    return d[:, :, :3] if d is not None and d.size else None


class Ep:
    """One episode: physics ticks of 0.1 s sim time, one recorded frame per tick."""

    def __init__(self, seed, rec):
        self.seed, self.rec = seed, rec
        self.q_cmd = Qr[0, :6].copy(); self.g_cmd = 0.0; self.g_tgt = 0.0
        self.step = 'open_gripper'; self.t_start = self.t_last = world.current_time; self.n_last = PHYS['n']
        self.force_on = False; self.F_steps = []; self.F_tick = self.Fd_tick = (0.0, 0.0); self.F_peak = self.F_peak_mean = self.Fd_peak = 0.0
        self.rel0 = None; self.rel_pick = None; self.rel_close = None; self.face_lat = None; self.steps = []; self.notes = {}
        # in-hand drift per window, max of [grasp-point mm, rotation deg, tip mm] (close -> grip gate is logged only)
        self.win = {'close_to_gate': [0.0, 0.0, 0.0], 'carry': [0.0, 0.0, 0.0], 'insert_lock': [0.0, 0.0, 0.0]}
        self.guard_N = None; self.frozen = None; self.froze = False; self.eff_scale = 1.0
        self.robot_contact = {'max_N': 0.0, 'link': None, 'step': None, 'frame': None}; self.table_close = 0.0
        self.support = []        # per frame: mean over the physics steps of |lock force on the cap| (normal forces only)
        self.cap_pos = []        # per frame: cap position (m), for the at-rest test

    def substep(self, qt, render):
        rate = GT / 1.0 if self.g_cmd > self.g_tgt / GT else 2 * GT    # close in ~1 s, open in ~0.5 s
        self.g_tgt = float(np.clip(self.g_tgt + np.sign(self.g_cmd * GT - self.g_tgt) * rate * dt,
                                   min(self.g_tgt, self.g_cmd * GT), max(self.g_tgt, self.g_cmd * GT)))
        if self.frozen is not None:            # push guard tripped earlier in this tick: hold the measured joints
            qt = self.frozen
        art.apply_action(ArticulationAction(joint_positions=np.r_[qt, self.g_tgt], joint_indices=np.r_[ARM, GI]))
        world.step(render=render)
        Fm = np.asarray(cap_contacts.get_contact_force_matrix(dt=dt), float).reshape(-1, 3)
        rob = np.linalg.norm(Fm[len(ENV_FILTERS):], axis=1)
        nf = np.where(FINGER, 0.0, rob)
        self.F_steps.append(np.r_[Fm[:4].ravel(), nf.max(), rob[FINGER].max()])   # env vectors + robot non-finger/finger |F|
        if nf.max() > self.robot_contact['max_N']:
            j = int(np.argmax(nf))
            self.robot_contact = {'max_N': round(float(nf.max()), 3), 'link': ROBOT_LINKS[j].split('/')[-1],
                                  'step': self.step, 'frame': self.rec.frames()}
        if self.step == 'close_and_lift' and self.rec.frames() - self.k0 < 23:        # fingers closing (real 727-750)
            self.table_close = max(self.table_close, float(Fm[3, 2]))
        # (1) TRUE push: contact force of lock + box + panel on the cap, along the port axis (into the dock = +)
        push = float(-(Fm[:3].sum(0)) @ U)
        js = q_meas()
        if self.guard_N is not None and push > self.guard_N and self.frozen is None:
            self.frozen = js[ARM].copy(); self.froze = True          # every physics step, not only at 10 Hz
        # (2) the phase 1 estimate from the arm drive torques at the tool (includes the grip-loop torques)
        jv = np.asarray(art.get_joint_velocities(), float)
        tau = np.clip(K * (qt - js[ARM]) - DMP * jv[ARM], -EFF * self.eff_scale, EFF * self.eff_scale)
        return push, float((np.linalg.pinv(p2lib.jac(CH_TOOL, js[ARM]).T) @ tau)[:3] @ U)

    def tick(self, q_next, g_cmd=None):
        if g_cmd is not None:
            self.g_cmd = float(g_cmd)
        q0 = self.q_cmd.copy(); q_next = np.asarray(q_next, float); F = []; self.F_steps = []; self.froze = False
        for s in range(SUB):
            a = (s + 1) / SUB
            F.append(self.substep((1 - a) * q0 + a * q_next, False))
        if args.render:
            render_frame()
        dtf = world.current_time - self.t_last; self.t_last = world.current_time
        nst = PHYS['n'] - self.n_last; self.n_last = PHYS['n']
        if abs(dtf - SUB * dt) > 1e-6 or nst != SUB:      # rec10: 11 physics steps per frame, rec10b: 14
            raise RuntimeError(f'frame advanced {dtf:.6f} s of sim time and {nst} physics steps, expected '
                               f'{SUB * dt:.6f} s and {SUB}')
        if args.max_frames and self.rec.frames() >= args.max_frames:
            raise MaxFrames()
        self.q_cmd = self.frozen if self.frozen is not None else q_next; self.frozen = None; F = np.array(F)
        self.F_tick = (float(F[:, 0].mean()), float(F[:, 0].max()))
        self.Fd_tick = (float(F[:, 1].mean()), float(F[:, 1].max()))
        if self.force_on:
            self.F_peak = max(self.F_peak, self.F_tick[1]); self.F_peak_mean = max(self.F_peak_mean, self.F_tick[0])
            self.Fd_peak = max(self.Fd_peak, float(np.abs(F[:, 1]).max()))     # |estimate|: it reads negative (pull)
        self.record()

    def record(self):
        q = q_meas(); Tc = cap_T(); Te = ee_T()
        T_rel = np.linalg.inv(CH_EE.fk(q[ARM])) @ Tc
        ref, w = None, None
        if self.rel0 is not None:
            if self.step in ('insert', 'lock'): ref, w = self.rel0, 'insert_lock'      # standoff -> end of lock
        elif self.rel_pick is not None: ref, w = self.rel_pick, 'carry'                  # grip gate -> standoff
        elif self.rel_close is not None: ref, w = self.rel_close, 'close_to_gate'        # close start -> grip gate (log)
        if ref is not None:
            self.win[w] = [max(a, b) for a, b in zip(self.win[w], p2lib.inhand_drift(ref, T_rel))]
        depth, lat, tilt = p2lib.tip_metrics(Tc, P, U)
        if self.face_lat is None and self.step == 'insert' and depth >= 0:
            self.face_lat = lat * 1000
        wr = rgb('wrist') if args.render else None; ex = rgb('ext') if args.render else None
        truth = {'cap_T': Tc.ravel(), 'ee_T': Te.ravel(), 'F_push_mean_max': self.F_tick, 'F_drive_mean_max': self.Fd_tick,
                 'inhand_vs_nominal': p2lib.offset_capframe(T_REL_NOM, T_rel), 'depth_lat_tilt': [depth, lat, tilt],
                 'gripper_target': self.g_tgt,
                 'F_contact_steps': np.array(self.F_steps) if self.F_steps else np.zeros((SUB, 14))}
        Fs = np.array(self.F_steps) if self.F_steps else np.zeros((SUB, 14))
        self.support.append(float(np.linalg.norm(Fs[:, :3], axis=1).mean())); self.cap_pos.append(Tc[:3, 3].copy())
        qp = np.r_[q[ARM], np.clip(q[GI], *GCLIP)]
        self.rec.add(world.current_time - self.t_start, world.current_time, qp, p2lib.STEP_PHASE[self.step],
                     self.q_cmd, self.g_cmd, wr, ex, truth)

    def begin(self, name):
        self.step = name; self.k0 = self.rec.frames()

    def end(self, ok, text):
        self.steps.append([self.step, bool(ok), round((self.rec.frames() - self.k0) / 10.0, 1), text])
        print(f'[ep {self.seed}] {self.step}: {"OK" if ok else "FAIL"} {text}', flush=True)
        return ok

    def replay(self, a, b, q_end, w_end=None, g_cmd=None):
        for q in p2lib.residual_replay(Qr, a, b, self.q_cmd, q_end, w_end):
            self.tick(q, g_cmd)

    def correct(self, T_cap_des, gain=0.7):
        """Joint-space integrator on the measured joints + true cap pose: q_cmd += gain (IK(T_ee_des) - q_meas)."""
        q = q_meas()[ARM]; T_rel = np.linalg.inv(CH_EE.fk(q)) @ cap_est()
        q_des, _ = p2lib.ik(CH_EE, T_cap_des @ np.linalg.inv(T_rel), q)
        return self.q_cmd + gain * (q_des - q)

    def cap_err(self, T_cap_des, true=False):
        """tip off-axis mm, attitude error deg, axial error mm of the ESTIMATED cap (true=True: the true cap)."""
        Tc = cap_T() if true else cap_est(); _, lat, _ = p2lib.tip_metrics(Tc, P, U)
        e = p2lib.pose_err(T_cap_des, Tc)
        return lat * 1000, float(np.degrees(np.linalg.norm(e[3:]))), float(e[:3] @ U * 1000)


def set_arm_effort_scale(e, k):
    """Arm joint effort caps = k x the URDF caps (cfg robot.arm_max_force), at runtime."""
    art._articulation_view.set_max_efforts(np.array([EFF * k]), joint_indices=np.array(ARM)); e.eff_scale = k


from types import SimpleNamespace
X = SimpleNamespace(cap_T=cap_T, cap_est=cap_est, q_meas=q_meas, P=P, U=U, TH=TH, FLOOR=FLOOR, ARM=ARM, CH_EE=CH_EE,
                    set_arm_effort_scale=set_arm_effort_scale)


def shift_T(o):
    """World transform that moves the hand so the PICK yields cap-frame offset o (m) vs the nominal grasp."""
    Tc0 = cap_T(); return p2lib.trans(-Tc0[:3, :3] @ o)


def run_episode(seed, repeat=0):
    rng = np.random.default_rng(seed)
    ih = cfg['cap']['in_hand'].get('phase2_range_capframe_mm')
    if ih:
        o = np.array([0.0, rng.uniform(*ih['along_pad_y']), rng.uniform(*ih['toward_palm_z'])]) * 1e-3
    else:
        o = np.zeros(3)
    EST['T'], bias = p2lib.draw_bias(rng, U)
    name = f'{args.prefix}_{V}_s{seed:03d}' + (f'_r{repeat}' if repeat else '')
    world.reset(); init_views()
    art._articulation_view.set_max_efforts(np.array([EFF]), joint_indices=np.array(ARM))     # URDF caps (insert sets x0.3)
    q = np.zeros(len(names)); q[ARM] = Qr[0, :6]
    for n_, mm in rc['mimic'].items(): q[names.index(n_)] = -mm['offset']
    art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(names)))
    art.apply_action(ArticulationAction(joint_positions=np.r_[Qr[0, :6], 0.0], joint_indices=np.r_[ARM, GI]))
    for i in range(int(0.5 / dt)): world.step(render=False)
    for i in range(cfg['render']['warmup_frames'] if args.render else 0): world.render()        # no physics
    ok_c, bad_c, n_c = scene_checks.colliders_ok(stage, COLL_REF)
    if not ok_c:
        print(f'[ep {seed}] REFUSED: colliders differ from the built USD: {bad_c}', flush=True); return None
    ok_p, probe = scene_checks.collider_probe(cfg)
    Fm = np.asarray(cap_contacts.get_contact_force_matrix(dt=dt), float).reshape(-1, 3)
    probe['cap_on_table_N'] = round(float(Fm[3, 2]), 3)          # sanity: ~ m g = 0.98 N at rest
    probe['cap_start_xyz_mm'] = (cap_T()[:3, 3] * 1000).round(3).tolist()
    print(f'[ep {seed}] collider probe {json.dumps(probe, default=str)}', flush=True)
    if not ok_p:
        print(f'[ep {seed}] REFUSED: collider probe differs from the cfg geometry', flush=True); return None
    topics = {'wrist': ee_path + '/wrist_cam', 'ext': '/World/side_cam'} if args.render else {}
    rec = EpisodeRecorder(OUT, name, p2lib.PHASES, cfg['dataset']['rate_hz'], tuple(cfg['dataset']['image_size']),
                          topics, images=bool(args.render))
    if args.force_error:
        raise RuntimeError('forced error (--force_error)')
    e = Ep(seed, rec); e.notes['probe'] = probe; e.notes['est_bias'] = bias; e.begin('open_gripper'); e.record(); e.end(True, 'gripper open before the search')
    fail = None
    T_cap_table = cap_T(); Tsh = shift_T(o)
    q_g, _ = p2lib.ik(CH_EE, Tsh @ CH_EE.fk(Qr[726, :6]), Qr[726, :6])
    tip0 = FT.lowest_capz(q_g, T_cap_table) * 1000; raise_mm = 0.0
    if args.tip_clearance_mm is not None:      # dev5: fingertips below the head closed onto the 30 mm flange
        raise_mm = max(0.0, cfg['cap']['head_z_min'] * 1000 + args.tip_clearance_mm - tip0)
        Tsh = p2lib.trans([0, 0, raise_mm * 1e-3]) @ Tsh
    q_g, _ = p2lib.ik(CH_EE, Tsh @ CH_EE.fk(Qr[726, :6]), Qr[726, :6])
    e.notes['grasp_height'] = {'fingertip_lowest_capz_mm_sampled': round(tip0, 2), 'raise_mm': round(raise_mm, 2),
                               'fingertip_lowest_capz_mm_applied': round(FT.lowest_capz(q_g, T_cap_table) * 1000, 2),
                               'head_bottom_capz_mm': cfg['cap']['head_z_min'] * 1000, 'finger_for_check': 0.70,
                               'toward_palm_applied_mm': round(o[2] * 1000 - raise_mm, 2)}
    try:
        for name_, a, b in p2lib.REAL_STEPS:
            e.begin(name_)
            if name_ in ('search', 'localize'):
                e.replay(a, b, Qr[b - 1, :6]); e.end(True, 'real joints replayed')
            elif name_ in ('servo', 'approach'):
                qt, err = p2lib.ik(CH_EE, Tsh @ CH_EE.fk(Qr[b - 1, :6]), Qr[b - 1, :6])
                e.replay(a, b, qt); e.end(err < 1e-4, f'target = real frame {b - 1} shifted by {np.round(Tsh[:3, 3] * 1000, 1).tolist()} mm (IK {err * 1000:.3f} mm)')
                if name_ == 'approach':
                    d_grasp = qt - Qr[b - 1, :6]
                    q_up, _ = p2lib.ik(CH_EE, p2lib.trans([0, 0, TH['close_lift']]) @ CH_EE.fk(qt), qt)
                    d_up = q_up - Qr[b - 1, :6]
            elif name_ == 'close_and_lift':
                # lift the hand 1.5 mm while the fingers close (1 s), like the real close_and_lift, then the real lift
                e.rel_close = np.linalg.inv(CH_EE.fk(q_meas()[ARM])) @ cap_T()
                for i in range(a, b):
                    e.tick(Qr[i, :6] + d_grasp + min(1.0, (i - a + 1) / 10.0) * (d_up - d_grasp), 1.0)
                e.notes['table_force_close_N'] = round(e.table_close, 2)
                rise = (cap_T()[2, 3] - T_cap_table[2, 3]) * 1000; g = q_meas()[GI]
                e.end(rise > 30, f'cap rise {rise:.1f} mm, finger {g:.3f}')
            elif name_ == 'grip_gate':
                rise = (cap_T()[2, 3] - T_cap_table[2, 3]) * 1000; g = float(q_meas()[GI])
                ok = rise > 30 and 0.2 < g < 0.78
                e.replay(a, b, Qr[b - 1, :6] + d_up)
                T_rel = np.linalg.inv(CH_EE.fk(q_meas()[ARM])) @ cap_T()
                e.notes['inhand_after_pick_vs_nominal_capframe_mm_deg'] = p2lib.offset_capframe(T_REL_NOM, T_rel).round(2).tolist()
                e.notes['finger_after_pick'] = round(g, 4); e.rel_pick = T_rel
                e.end(ok, f'finger {g:.3f}, cap rise {rise:.1f} mm')
                if not ok: fail = name_; break
            elif name_ in ('grasp_home', 'carry'):
                e.replay(a, b, Qr[b - 1, :6]); e.end(True, 'real joints replayed (residual -> 0)')
            elif name_ == 'align':
                e.force_on = True
                q = q_meas()[ARM]; T_rel = np.linalg.inv(CH_EE.fk(q)) @ cap_est()
                Tso = p2lib.cap_target(P, U, TH['standoff'])
                q_so, err = p2lib.ik(CH_EE, Tso @ np.linalg.inv(T_rel), Qr[b - 1, :6])
                e.replay(a, p2lib.REAL_FRAMES['align_move_end'] + 1, q_so)
                held, k_end = 0, b - a + args.extra_frames
                while e.rec.frames() - e.k0 < k_end:
                    lat, ang, ax = e.cap_err(Tso)
                    held = held + 1 if (lat <= TH['align_mm'] and ang <= TH['align_deg'] and abs(ax) < 2.0) else 0
                    if held >= 5 and e.rec.frames() - e.k0 >= b - a:
                        break
                    e.tick(e.q_cmd if held >= 5 else e.correct(Tso))
                lat, ang, ax = e.cap_err(Tso); tl, ta, tx = e.cap_err(Tso, true=True)
                e.rel0 = np.linalg.inv(CH_EE.fk(q_meas()[ARM])) @ cap_T()
                e.notes['align'] = {'est_lat_mm': round(lat, 3), 'est_ang_deg': round(ang, 3), 'est_axial_mm': round(ax, 3),
                                    'true_lat_mm': round(tl, 3), 'true_ang_deg': round(ta, 3), 'true_axial_mm': round(tx, 3)}
                ok = held >= 5
                e.end(ok, f'estimate: tip {lat:.2f} mm off the axis, {ang:.2f} deg, axial {ax:.2f} mm; TRUE: {tl:.2f} mm, '
                          f'{ta:.2f} deg, axial {tx:.2f} mm (IK seed real f{b - 1})')
                if not ok: fail = name_; break
            elif name_ == 'insert':
                ok, text = contact_steps.insert(e, b - a, X)
                e.end(ok, text)
                if not ok: fail = name_; break
            elif name_ == 'lock':
                ok, text = contact_steps.lock(e, b - a, X)
                e.end(ok, text)
            elif name_ == 'release':
                e.force_on = False
                for _ in range(p2lib.REAL_FRAMES['release_open_end'] - a): e.tick(e.q_cmd, 0.0)
                T0 = CH_EE.fk(e.q_cmd); n = p2lib.REAL_FRAMES['backout_end'] - p2lib.REAL_FRAMES['release_open_end']
                for i in range(n):
                    w = p2lib.smoothstep((i + 1) / n)
                    qt, _ = p2lib.ik(CH_EE, p2lib.trans(-U * 0.10 * w) @ T0, e.q_cmd); e.tick(qt)
                e.notes['backout_end_frame'] = e.rec.frames()
                for _ in range(b - p2lib.REAL_FRAMES['backout_end']): e.tick(e.q_cmd)
                d, lat, _ = p2lib.tip_metrics(cap_T(), P, U)
                e.notes['after_release_depth_mm'] = round(d * 1000, 2)
                # lock contact filter check: hand gone, the cap rests in the lock -> lock + box + panel carry its weight
                Fm = np.asarray(cap_contacts.get_contact_force_matrix(dt=dt), float).reshape(-1, 3)
                e.notes['lock_support_instant_N'] = round(float(np.linalg.norm(Fm[:3].sum(0))), 3)
                e.end(True, f'gripper open, hand backed out 10 cm along the port axis; cap depth {d * 1000:.1f} mm')
            elif name_ == 'lock_home':
                e.replay(a, b, Qr[b - 1, :6]); e.end(True, 'at the home pose (real joints)')
            if args.stop_after == name_:
                fail = fail or f'stopped after {name_} (dev)'; break
    except MaxFrames:
        fail = f'max_frames {args.max_frames} (smoke run)'
    return finish(e, rec, o, fail)


def finish(e, rec, o, fail):
    lk = e.notes.get('lock', {}); ins = e.notes.get('insert', {})
    reasons = []
    if e.F_peak > TH['push_N']: reasons.append(f'push {e.F_peak:.1f} N > {TH["push_N"]}')
    for w, txt in (('carry', 'grip gate -> standoff'), ('insert_lock', 'standoff -> end of lock')):
        g_mm, g_deg, _ = e.win[w]
        if g_mm > TH['grasp_mm'] or g_deg > TH['grasp_deg']:
            reasons.append(f'in-hand {w}: grasp point {g_mm:.2f} mm / {g_deg:.2f} deg > {TH["grasp_mm"]} mm / {TH["grasp_deg"]} deg ({txt})')
    w = float(cfg['cap']['mass']) * 9.81; bo = e.notes.get('backout_end_frame')
    if bo is not None and len(e.support) >= bo + 11:     # 1 s after the back-out, hand gone
        # The contact force matrix has NORMAL forces only (no friction), so this is a contact test, not a weight balance:
        # lock normal force >= 0.3 m g, cap at rest (< 0.05 mm over the second), depth after release >= 56 mm.
        e.notes['lock_support_N'] = round(float(np.mean(e.support[bo:bo + 10])), 3)
        mot = max(float(np.linalg.norm(p - e.cap_pos[bo]) * 1000) for p in e.cap_pos[bo:bo + 11])
        e.notes['released_cap_motion_mm'] = round(mot, 4)
        if e.notes['lock_support_N'] < 0.3 * w or mot >= 0.05 or (e.notes.get('after_release_depth_mm') or 0) < TH['depth_mm']:
            reasons.append(f'lock contact check: lock normal {e.notes["lock_support_N"]} N (need >= {0.3 * w:.2f}), cap motion '
                           f'{mot:.3f} mm/s (need < 0.05), depth after release {e.notes.get("after_release_depth_mm")} mm')
    tc = e.notes.get('table_force_close_N'); cg = e.win['close_to_gate']
    if tc is not None and tc > TH['close_table_N']:
        reasons.append(f'close: table force {tc:.1f} N > {TH["close_table_N"]} N')
    if rec.frames() > 800 and (cg[0] > TH['close_mm'] or cg[1] > TH['close_deg']):
        reasons.append(f'close -> grip gate: grasp point {cg[0]:.2f} mm / {cg[1]:.2f} deg > {TH["close_mm"]} mm / {TH["close_deg"]} deg')
    if e.face_lat is not None and e.face_lat > TH['face_mm']: reasons.append(f'tip {e.face_lat:.2f} mm off axis at the face')
    seated = lk.get('cap_turn_deg', 0) >= TH['turn_deg'] and lk.get('depth_mm', 0) >= TH['depth_mm'] \
        and e.notes.get('after_release_depth_mm', 0) >= TH['depth_mm']
    success = fail is None and seated and not reasons
    ok_c, bad_c, n_c = scene_checks.colliders_ok(stage, COLL_REF)
    if not ok_c:
        print(f'[ep {e.seed}] NOT SAVED: colliders changed during the episode: {bad_c}', flush=True)
        import shutil; shutil.rmtree(rec.dir, ignore_errors=True); return None
    labels = {'success': bool(success), 'operator_label': False, 'real': False,
              'pipeline': 'isaac phase2 scripted expert (expert.py)', 'failed_step': fail,
              'steps': e.steps, 'note': 'auto: ' + ('all checks passed' if success else '; '.join(reasons) or f'failed at {fail}' or 'not seated'),
              'seconds': round(rec.frames() / 10.0, 1),
              'sim': {'version': V, 'cfg_sha256': cfg['cfg_sha256'], 'seed': e.seed,
                      'phase1_base': open(os.path.join(common.HERE, 'PHASE1_BASE.txt')).read().split()[0],
                      'inhand_sampled_capframe_mm': (o * 1000).round(2).tolist(),
                      'inhand_after_pick_vs_nominal_capframe_mm_deg': e.notes.get('inhand_after_pick_vs_nominal_capframe_mm_deg'),
                      'finger_after_pick': e.notes.get('finger_after_pick'),
                      'push_force_peak_N': round(e.F_peak, 2), 'push_force_peak_tick_mean_N': round(e.F_peak_mean, 2),
                      'push_force_def': 'max over physics steps of the true contact force (lock + box + panel) on the cap along the port axis, align..lock',
                      'drive_torque_force_peak_N': round(e.Fd_peak, 2), 'collider_probe': e.notes.get('probe'),
                      'inhand_drift': {w: {'grasp_point_mm': round(v[0], 3), 'rotation_deg': round(v[1], 3), 'tip_equiv_mm': round(v[2], 3)}
                                       for w, v in e.win.items()},
                      'inhand_drift_def': 'max over the window of the cap pose in end_effector_link vs the window start: grasp point = head centre (cap z 170 mm); close_to_gate is logged only',
                      'slip_mm': round(e.win['insert_lock'][2], 3), 'slip_carry_mm': round(e.win['carry'][2], 3),
                      'robot_contact_outside_fingers': e.robot_contact, 'table_force_close_N': e.notes.get('table_force_close_N'), 'tip_off_axis_at_face_mm': None if e.face_lat is None else round(e.face_lat, 3),
                      'align': e.notes.get('align'), 'insert': ins, 'lock': lk,
                      'depth_mm': lk.get('depth_mm'), 'turn_deg': lk.get('cap_turn_deg'),
                      'after_release_depth_mm': e.notes.get('after_release_depth_mm'), 'lock_support_N': e.notes.get('lock_support_N'),
                      'lock_support_def': 'mean over 1 s after the back-out of |lock contact force on the cap| (contact force matrix = NORMAL forces only, no friction: a contact test, not a weight balance); pass >= 0.3 m g, cap motion < 0.05 mm, depth >= 56 mm',
                      'released_cap_motion_mm': e.notes.get('released_cap_motion_mm'),
                      'lock_support_instant_N': e.notes.get('lock_support_instant_N'), 'grasp_height': e.notes.get('grasp_height'),
                      'bodies_sleep_threshold_0': n_awake,
                      'est_bias': e.notes.get('est_bias'), 'keying_gate': e.notes.get('keying_gate'),
                      'reject_reasons': reasons, 'rejected': bool(reasons), 'colliders_checked': n_c,
                      'thresholds': TH, 'physics_hz': round(1 / dt), 'substeps_per_frame': SUB,
                      'gripper_obs': 'qpos[:,6] = measured right_finger_bottom_joint clipped to %s; cmd_grip = binary command' % GCLIP}}
    meta = rec.close(labels)
    print(f'[ep {e.seed}] saved {rec.dir}: {meta["frames"]} frames, success {success}, push {e.F_peak:.1f} N, '
          f'in-hand {json.dumps(e.win)}, robot contact {e.robot_contact}, table at close {e.notes.get("table_force_close_N")} N, '
          f'reasons {reasons}, fail {fail}', flush=True)
    return labels


if args.lagtest and args.render:
    lag, dts = scene_checks.step_lagtest(art, world, names, ARM, GI, rgb, Qr, cfg['render']['warmup_frames'], SUB, render_frame)
    if lag != 0 or any(abs(x - SUB * dt) > 1e-6 for x in dts):      # fail the run: images or timing would be wrong
        raise RuntimeError(f'lag test failed: image lag {lag} frames (must be 0), sim dt per frame {dts} (must be {SUB * dt})')
summary = []; crashed = []
for i, s in enumerate(args.seeds):
    t0 = time.time(); r = args.seeds[:i].count(s)       # a repeated seed gets _r1, _r2 ... (determinism check)
    try:
        lab = run_episode(s, r)
    except Exception:
        traceback.print_exc(); sys.stderr.flush(); lab = None; crashed.append(s)
        print(f'[expert] EPISODE CRASHED seed {s} repeat {r}', flush=True)
    summary.append({'seed': s, 'repeat': r, 'wall_s': round(time.time() - t0, 1), 'crashed': s in crashed and lab is None,
                    'labels': lab})
    json.dump(summary, open(os.path.join(OUT, f'run_summary_{args.seeds[0]}_{args.seeds[-1]}.json'), 'w'), indent=1)
print(f'[expert] done, crashed {crashed}', flush=True)
print(f'[expert] exit_code {1 if crashed else 0}', flush=True)     # run.sh turns this line into its exit code
app.close()
