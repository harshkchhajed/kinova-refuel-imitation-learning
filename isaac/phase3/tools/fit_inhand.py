"""Laptop: estimate the real in-hand cap pose from the blue-head silhouette in real wrist frames.
Model: cap_1 CAD (welded), head = faces with z >= 140 mm, drawn back-to-front (painter) with the fitted wrist
camera (scene_cfg.yaml: fx, optical correction) at the recorded joint angles. Unknown: 6-dof offset of the cap in
end_effector_link from the nominal grasp (FK at frame 740 + the table pose). Loss: 1 - IoU(model head, real blue).
    python3 fit_inhand.py URDF [frames...]"""
import sys, json, os, cv2, numpy as np, yaml, fk
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'phase1'); D = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
cfg = yaml.safe_load(open(f'{P1}/scene_cfg.yaml')); wc = cfg['cameras']['wrist']
F = fk.FK(sys.argv[1]); Q = np.load(D + '/data.npz')['qpos']
groups = {'carry_f900': [900], 'insert_f1075_f1300_f1560': [1075, 1300, 1560],
          'insert_constrained_to_port': [1075, 1300, 1560]}
S = 4; W, H = 320 * S, 240 * S; fx = wc['fx'] / 2 * S
def read(p):
    v, f = [], []
    for l in open(p):
        if l.startswith('v '): v.append([float(x) * 1e-3 for x in l.split()[1:4]])
        elif l.startswith('f '): f.append([int(x) - 1 for x in l.split()[1:4]])
    return np.array(v), np.array(f)
v, f = read(os.path.join(P1, 'assets', 'cad', 'cap_1.obj'))
head = np.all(v[f][:, :, 2] >= 0.140 - 1e-6, axis=1)
# the white tag paper (56 mm square on the head top) hides the head side faces near the top edge: add it
hp = 0.040 / cfg['tags']['black_frac'] / 2; nv = len(v)
v = np.r_[v, [[-hp, -hp, 0.2004], [hp, -hp, 0.2004], [hp, hp, 0.2004], [-hp, hp, 0.2004]]]
f = np.r_[f, [[nv, nv + 1, nv + 2], [nv, nv + 2, nv + 3]]]; head = np.r_[head, [False, False]]
C = np.eye(4); C[:3, :3] = R.from_euler('xyz', wc.get('optical_correction_rpy_deg', [0, 0, 0]), degrees=True).as_matrix()
def T_cam(i): return fk.cam_optical(F, Q[i, :6]) @ C
def T_ee(i): return F.link('end_effector_link', dict(zip(fk.ARM, Q[i, :6])))
Tcap_table = np.eye(4); Tcap_table[:3, :3] = R.from_euler('z', cfg['cap']['tag_yaw_deg'] + cfg['cap']['mesh_yaw_from_tag_deg'], degrees=True).as_matrix()
Tcap_table[:3, 3] = [*cfg['cap']['xy'], cfg['table']['top_z']]
T_rel0 = np.linalg.inv(T_ee(740)) @ Tcap_table
def off(p):
    T = np.eye(4); T[:3, :3] = R.from_rotvec(np.radians(p[3:])).as_matrix(); T[:3, 3] = np.asarray(p[:3]) * 1e-3; return T
def model_mask(i, T_rel):
    Tc = np.linalg.inv(T_cam(i)) @ T_ee(i) @ T_rel
    pc = v @ Tc[:3, :3].T + Tc[:3, 3]
    if (pc[:, 2] < 0.01).any(): return np.zeros((240, 320), bool)
    uv = np.c_[fx * pc[:, 0] / pc[:, 2] + W / 2, fx * pc[:, 1] / pc[:, 2] + H / 2]
    img = np.zeros((H, W), np.uint8)
    for t in np.argsort(-pc[f].mean(1)[:, 2]):
        cv2.fillConvexPoly(img, np.round(uv[f[t]]).astype(np.int32), 2 if head[t] else 1)
    return cv2.resize((img == 2).astype(np.uint8), (320, 240), interpolation=cv2.INTER_AREA) > 0
def real_mask(i):
    m = cv2.inRange(cv2.cvtColor(cv2.imread(f'{D}/wrist/{i:06d}.jpg'), cv2.COLOR_BGR2HSV), (95, 90, 40), (125, 255, 255))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))
PORT = np.array(cfg['dock']['port_entry']); U_IN = np.array([1.0, 0, 0])
def port_err(T_rel, fr=1560):
    """tip off-axis (mm) and depth (mm) at the locked frame for this in-hand pose (real run: 0.1 mm, ~60 mm)"""
    T = T_ee(fr) @ T_rel; d = (T[:3, 3] - PORT) @ U_IN
    return np.linalg.norm(T[:3, 3] - PORT - d * U_IN) * 1000, d * 1000
CONSTRAIN = False
def loss(p, frames, R_):
    T = T_rel0 @ off(p)
    l = 1 - np.mean([(model_mask(i, T) & R_[i]).sum() / max((model_mask(i, T) | R_[i]).sum(), 1) for i in frames])
    if CONSTRAIN:
        lat, dep = port_err(T); l += 0.02 * ((lat / 2.0) ** 2 + ((dep - 60.0) / 3.0) ** 2)
    return l
if len(sys.argv) > 2 and sys.argv[2] == '--score':
    # python3 fit_inhand.py URDF --score push_report.json : IoU of a given in-hand pose (cap in end_effector_link)
    T = np.array(json.load(open(sys.argv[3]))['inhand_sim_T_rel'])
    res = {}
    for i in [900, 1075, 1300, 1560]:
        R_ = real_mask(i); M_ = model_mask(i, T)
        res[i] = round(float((M_ & R_).sum() / max((M_ | R_).sum(), 1)), 3)
    d_nom = np.linalg.inv(T_rel0) @ T
    res['vs_nominal_mm'] = np.round(d_nom[:3, 3] * 1000, 2).tolist(); res['locked_f1560_tip_off_axis_mm_and_depth_mm'] = np.round(port_err(T), 1).tolist()
    vis = []
    for i in [1075, 1300, 1560]:
        im = cv2.imread(f'{D}/wrist/{i:06d}.jpg')
        for T_, col in [(T_rel0, (0, 0, 255)), (T, (0, 255, 0))]:
            cs, _ = cv2.findContours(model_mask(i, T_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, col, 1)
        vis.append(im)
    cv2.imwrite(f'{P1}/sheets/inhand_score_sim_grasp.png', np.hstack(vis))
    print(json.dumps(res)); json.dump(res, open(f'{P1}/sheets/inhand_score_sim_grasp.json', 'w'), indent=1)
    sys.exit(0)
out = {'T_rel_nominal': T_rel0.round(5).tolist(), 'nominal_locked_f1560_tip_off_axis_mm_and_depth_mm': np.round(port_err(T_rel0), 1).tolist()}
for g, frames in groups.items():
    CONSTRAIN = g.endswith('constrained_to_port')
    R_ = {i: real_mask(i) for i in frames}
    l0 = loss(np.zeros(6), frames, R_)
    best = None
    for x0 in [np.zeros(6), np.array([0, 0, 10, 0, 0, 0.]), np.array([0, 0, -10, 0, 0, 0.])]:
        r = minimize(loss, x0, args=(frames, R_), method='Powell', options={'xtol': 0.05, 'ftol': 1e-4, 'maxfev': 4000})
        if best is None or r.fun < best.fun: best = r
    T = T_rel0 @ off(best.x)
    # express the shift in the tool frame for reading (tool z = out between the fingers)
    Tt = F.link('tool_frame', dict(zip(fk.ARM, np.zeros(6)))); Te = F.link('end_effector_link', dict(zip(fk.ARM, np.zeros(6))))
    T_ee_tool = np.linalg.inv(Te) @ Tt
    d_tool = (np.linalg.inv(T_ee_tool) @ T)[:3, 3] - (np.linalg.inv(T_ee_tool) @ T_rel0)[:3, 3]
    out[g] = {'frames': frames, 'iou_nominal': round(1 - l0, 3), 'iou_fit': round(1 - best.fun, 3),
              'offset_capframe_mm_deg': np.round(best.x, 2).tolist(), 'shift_in_tool_frame_mm': np.round(d_tool * 1000, 1).tolist(),
              'rot_deg': round(float(np.degrees(np.linalg.norm(np.radians(best.x[3:])))), 2),
              'locked_f1560_tip_off_axis_mm_and_depth_mm': np.round(port_err(T), 1).tolist(),
              'iou_per_frame': [round(float((model_mask(i, T) & R_[i]).sum() / (model_mask(i, T) | R_[i]).sum()), 3) for i in frames],
              'T_rel': T.round(5).tolist()}
    print(g, json.dumps({k: v_ for k, v_ in out[g].items() if k != 'T_rel'}), flush=True)
    vis = []
    for i in frames:
        im = cv2.imread(f'{D}/wrist/{i:06d}.jpg')
        for T_, col in [(T_rel0, (0, 0, 255)), (T, (0, 255, 0))]:
            cs, _ = cv2.findContours(model_mask(i, T_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, col, 1)
        vis.append(im)
    cv2.imwrite(f'{P1}/sheets/inhand_fit_{g}.png', np.hstack(vis))
json.dump(out, open(f'{P1}/tools/inhand_fit.json', 'w'), indent=1)
