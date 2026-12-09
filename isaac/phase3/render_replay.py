"""Split method, render half: images for episodes recorded physics-only (segment.py --render 0, any GPU), rendered on
GPU 2 under one or more looks. Per frame the recorded state is replayed kinematically (all joints from
_sim_truth q_full, cap pose from cap_T, cap kinematic and non-colliding), one physics step carries the teleport to the
renderer, then the live recorder's own frame procedure (3 render-only updates, read after the 3rd) and camera draw
(delay, noise, JPEG round trip, then the recorder's q 90 write).

    GPU=2 ./run3.sh render_replay.py --render 1 --episodes out/.../seg_train_s000001 ... --looks 0 1 2 --out OUT
-> OUT/<episode>_L<look>/ (ep_record, labels.sim.rand.look = that look, labels.sim.render = how it was made).
Look 0 is the look live recording would have used for that seed: --match compares it with a live episode's JPEGs."""
import argparse, copy, json, os, time  # noqa: E401

import numpy as np

import p3env as E
import randomize, seg_data  # noqa: E401
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', nargs='+', required=True)
ap.add_argument('--looks', type=int, nargs='+', default=[0])
ap.add_argument('--match', default=None, help='a LIVE episode dir of the same seed: per-frame JPEG difference vs look 0')
a, _ = ap.parse_known_args()
assert E.args.render, 'render_replay needs --render 1 (GPU 2)'
st = E.stage
UsdPhysics.RigidBodyAPI(st.GetPrimAtPath('/World/cap')).CreateKinematicEnabledAttr(True)          # in memory only
UsdPhysics.CollisionAPI(st.GetPrimAtPath('/World/cap/collision')).CreateCollisionEnabledAttr(False)
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
# the kinematic cap must be posed through its USD xform (as phase 2 replay_video.py): set through the rigid-body view
# it stayed on the table and the replayed wrist frames had no cap (bench match 12-08: wrist mean diff 19.4 vs live)
CAP_X = SingleXFormPrim('/World/cap')


def render_one(src, look_id):
    meta = json.load(open(os.path.join(src, 'meta.json'))); L = meta['labels']; S = L['sim']
    z = np.load(os.path.join(src, 'data.npz'))
    tr = np.load(os.path.join(os.path.dirname(src.rstrip('/')), '_sim_truth', meta['name'] + '.npz'))
    rand = copy.deepcopy(S['rand']); rand['look'] = randomize.sample_look(rand['seed'], rand['mode'], look_id)
    E.LOOK.set_dock(rand['phys']['dock']); E.world.reset(); E.init_views(); E.LOOK.apply(rand['look'])
    for _ in range(E.cfg['render']['warmup_frames']): E.world.render()
    cam = None if (rand['look'] is None or rand['look'].get('nominal')) else rand['look']['camera']
    name = f'{meta["name"]}_L{look_id}'; rec = E.recorder(name); prev = None; t0 = time.time()
    qf, capT = tr['q_full'], tr['cap_T'].reshape(-1, 4, 4); keys = [k for k in tr.files]
    for k in range(len(z['t'])):
        q = qf[k]; Tc = capT[k]
        E.art.set_joint_positions(q); E.art.set_joint_velocities(np.zeros_like(q))
        E.art.apply_action(E.ArticulationAction(joint_positions=q))
        xyzw = R.from_matrix(Tc[:3, :3]).as_quat(); CAP_X.set_world_pose(Tc[:3, 3], np.r_[xyzw[3], xyzw[:3]])
        E.world.step(render=False); E.render_frame()
        cur = {'wrist': E.rgb('wrist'), 'ext': E.rgb('ext')}
        dl = cam['delay_frames'] if cam else 0; hist = (prev or []) + [cur]; src_img = hist[max(0, len(hist) - 1 - dl)]; prev = hist[-2:]
        wr = E.degrade(src_img['wrist'], cam, rand['seed'], 2 * k); ex = E.degrade(src_img['ext'], cam, rand['seed'], 2 * k + 1)
        rec.add(z['t'][k] - z['t'][0], z['t_sim'][k], z['qpos'][k], E.p2lib.PHASES[int(z['phase'][k])], z['cmd_q'][k], z['cmd_grip'][k],
                wr, ex, {kk: tr[kk][k] for kk in keys})
    S = copy.deepcopy(S); S['rand'] = rand
    S['render'] = {'method': 'replay (split: physics-only recording, kinematic replay render)', 'source': os.path.abspath(src),
                   'look_id': look_id, 'wall_s': round(time.time() - t0, 1), 'frames': int(len(z['t']))}
    L = copy.deepcopy(L); L['sim'] = S
    meta2 = rec.close(L); seg_data.add_train_keys(rec.dir)
    print(f'[replay] {rec.dir}: {meta2["frames"]} frames, look {look_id}, {S["render"]["wall_s"]} s wall', flush=True)
    return rec.dir


def match(replayed, live):
    import cv2
    out = {}
    for cam in ('wrist', 'ext'):
        fs = sorted(os.listdir(os.path.join(live, cam))); d = []
        for f in fs:
            A = cv2.imread(os.path.join(live, cam, f)).astype(float); B = cv2.imread(os.path.join(replayed, cam, f)).astype(float)
            d.append(float(np.abs(A - B).mean()))
        out[cam] = {'mean_abs_diff_per_frame': [round(x, 3) for x in d], 'max': round(max(d), 3), 'mean': round(float(np.mean(d)), 3)}
    print('[match] replay vs live', json.dumps({k: {kk: v[kk] for kk in ('mean', 'max')} for k, v in out.items()}), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(replayed.rstrip('/')), 'match_' + os.path.basename(replayed) + '.json'), 'w'))
    return out


if E.args.lagtest:                                  # same sharp step test as live recording (lag 0, 0.1 s per frame)
    E.lagtest()
t_all = time.time(); n = 0; crashed = []
for src in a.episodes:
    for lid in a.looks:
        try:
            d = render_one(src, lid); n += 1
            if a.match and lid == 0:          # a live episode dir, or a folder holding live episodes of the same names
                live = a.match if os.path.exists(os.path.join(a.match, 'meta.json')) else os.path.join(a.match, os.path.basename(src.rstrip('/')))
                match(d, live)
        except Exception:
            import traceback; traceback.print_exc(); crashed.append((src, lid))
print(f'[replay] done: {n} renders, crashed {crashed}, {time.time() - t_all:.0f} s wall', flush=True)
print(f'[expert] exit_code {1 if crashed else 0}', flush=True)
E.app.close()
