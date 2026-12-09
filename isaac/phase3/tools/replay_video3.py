"""Phase 3 copy of phase 2 tools/replay_video.py: also puts each episode's randomization (labels.sim.rand: dock pose
and look) on the stage before replaying it, so the video shows the scene the episode was recorded in.
Demo video of recorded episodes: KINEMATIC replay (robot joints from data.npz qpos, cap pose from
_sim_truth/<ep>.npz cap_T; no physics, the cap is made kinematic and non-colliding in memory) rendered on the
overview camera + wrist camera, 640x360 each side by side, every 4th recorded frame at 20 fps (~21 s per episode),
text overlay (episode, step, sim time, true tip off-axis, push, verdict at the end). H.264 via the system ffmpeg.

    GPU=2 ./run3.sh tools/replay_video3.py --episodes out/v0_real/dev_episodes/isaac_v0_real_s000 [...] [--prefix dev5]
-> out/<version>/videos/[<prefix>_]<episode>.mp4   (jobs/videos.sh runs it at the end of every job script)"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # phase3/
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', nargs='+', required=True)
ap.add_argument('--every', type=int, default=4)
ap.add_argument('--fps', type=int, default=20)
ap.add_argument('--spp', type=int, default=8)
ap.add_argument('--crf', type=int, default=28)
ap.add_argument('--out', default=None)
ap.add_argument('--prefix', default='', help='file name prefix, e.g. dev5 -> dev5_<episode>.mp4')
args = ap.parse_args()
metas = [json.load(open(os.path.join(e, 'meta.json'))) for e in args.episodes]
V = metas[0]['labels']['sim']['version']
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = common.load_cfg(V)
cfg['render']['spp_per_frame'] = args.spp
app = common.start_app(cfg, 640, 480)

import cv2
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
from isaacsim.core.utils.types import ArticulationAction

W, H = 640, 360
out_dir = args.out or os.path.join(common.OUT, V, 'videos'); os.makedirs(out_dir, exist_ok=True)
ctx = omni.usd.get_context(); ctx.open_stage(os.path.join(HERE, 'out', V, 'refuel_scene.usd')); stage = ctx.get_stage()
UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath('/World/cap')).CreateKinematicEnabledAttr(True)          # in memory only
UsdPhysics.CollisionAPI(stage.GetPrimAtPath('/World/cap/collision')).CreateCollisionEnabledAttr(False)
ov = UsdGeom.Camera.Define(stage, '/World/overview_cam')            # render_check's overview, 16:9
ov.CreateFocalLengthAttr(1.0); ov.CreateHorizontalApertureAttr(1.6); ov.CreateVerticalApertureAttr(0.9)
ov.CreateClippingRangeAttr(Gf.Vec2f(0.05, 30))
eye, tgt = np.array([1.45, -1.25, 0.95]), np.array([0.40, -0.10, 0.15])
z = eye - tgt; z /= np.linalg.norm(z); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = eye
UsdGeom.Xformable(ov).AddTransformOp().Set(Gf.Matrix4d(*T.T.ravel().tolist()))
rc = cfg['robot']
ee_path = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == 'end_effector_link'
           and p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
anns = {}
for k, (p, res) in {'overview': ('/World/overview_cam', (W, H)), 'wrist': (ee_path + '/wrist_cam', (640, 480))}.items():
    a = rep.AnnotatorRegistry.get_annotator('rgb'); a.attach([rep.create.render_product(p, res)]); anns[k] = a
cap_x = SingleXFormPrim('/World/cap')
from look_apply import LookApplier
LOOK = LookApplier(stage, cfg, HERE, ee_path)
world = common.make_world(cfg)
art = SingleArticulation(prim_path=rc['articulation_root'], name='gen3')
world.reset(); art.initialize()
names = list(art.dof_names)


def full_q(q7):
    q = np.zeros(len(names)); g = float(np.clip(q7[6], *rc['gripper_limits']))
    for i, n in enumerate(rc['arm_joints']): q[names.index(n)] = q7[i]
    q[names.index(rc['gripper_joint'])] = g
    for n, mm in rc['mimic'].items(): q[names.index(n)] = -(mm['gearing'] * g + mm['offset'])
    return q


def pose(q7, Tc, n_render):
    q = full_q(q7); qc = R.from_matrix(Tc[:3, :3]).as_quat()
    for _ in range(n_render):       # 3 rendered steps per frame: the annotator returns the frame from 2 calls earlier
        art.set_joint_positions(q); art.set_joint_velocities(np.zeros_like(q))
        art.apply_action(ArticulationAction(joint_positions=q))
        cap_x.set_world_pose(Tc[:3, 3], np.r_[qc[3], qc[:3]])
        world.step(render=True)
    o = np.asarray(anns['overview'].get_data())[:, :, :3]; w = np.asarray(anns['wrist'].get_data())[:, :, :3]
    wr = cv2.resize(w, (480, 360), interpolation=cv2.INTER_AREA)          # keep the 4:3 wrist view, pillarbox
    wbox = np.zeros((H, W, 3), np.uint8); wbox[:, 80:560] = wr
    return np.hstack([o, wbox])


def text(img, lines, color=(255, 255, 255), y0=22, scale=0.55):
    for i, (s, c) in enumerate(lines):
        y = y0 + i * 22
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c or color, 1, cv2.LINE_AA)


for ep, meta in zip(args.episodes, metas):
    t0 = time.time(); name = meta['name']; L = meta['labels']; S = L['sim']
    d = np.load(os.path.join(ep, 'data.npz'))
    tr = np.load(os.path.join(os.path.dirname(ep.rstrip('/')), '_sim_truth', name + '.npz'))
    capT = tr['cap_T'].reshape(-1, 4, 4); dlt = tr['depth_lat_tilt']; F = tr['F_push_mean_max'][:, 1]
    step_of, k = [], 0
    for st in L['steps']:
        n = 1 if st[0] == 'open_gripper' else int(round(st[2] * 10)); step_of += [st[0]] * n; k += n
    step_of += [step_of[-1] if step_of else 'replay'] * (len(d['t']) - len(step_of))
    frames = list(range(0, len(d['t']), args.every))
    rd = S.get('rand')
    if rd:
        LOOK.set_dock(rd['phys']['dock']); LOOK.apply(rd['look'])
    if 'q_full' in tr.files:                        # phase 3 truth: the full joint vector (fingers as simulated)
        qf = tr['q_full']; d = dict(d); d['qpos'] = np.c_[qf[:, [names.index(n) for n in rc['arm_joints']]], qf[:, names.index(rc['gripper_joint'])]]
    pose(d['qpos'][0], capT[0], cfg['render']['warmup_frames'])                 # path-tracer warm-up
    mp4 = os.path.join(out_dir, (args.prefix + '_' if args.prefix else '') + name + '.mp4')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2 * W}x{H}',
                           '-r', str(args.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(args.crf),
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4], stdin=subprocess.PIPE)
    verdict = 'SUCCESS' if L['success'] else 'REJECT' if S.get('rejected') else f"FAIL ({L.get('failed_step')})"
    vcol = (80, 255, 80) if L['success'] else (255, 80, 80)
    for j, f in enumerate(frames):
        img = pose(d['qpos'][f], capT[f], 3)
        push = F[f]
        lines = [(f'{name}   step: {step_of[f]}', None), (f'sim t {d["t"][f]:6.1f} s', None),
                 (f'tip off-axis {dlt[f, 1] * 1000:5.2f} mm   depth {dlt[f, 0] * 1000:6.1f} mm', None),
                 (f'push {push:6.1f} N', (255, 80, 80) if push > S['thresholds']['push_N'] else None)]
        if j >= len(frames) - 3 * args.fps:                 # last 3 s: the verdict
            lines.append((verdict, vcol))
            for r in (S.get('reject_reasons') or [])[:3]:
                lines.append((r[:95], vcol))
        text(img, lines)
        cv2.putText(img, 'wrist (D405)', (W + 90, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
    ff.stdin.close(); ff.wait()
    print(f'[video] {mp4}: {len(frames)} frames, {os.path.getsize(mp4) / 1e6:.2f} MB, {time.time() - t0:.0f} s wall, '
          f'ffmpeg exit {ff.returncode}', flush=True)
print('[video] done', flush=True)
app.close()
