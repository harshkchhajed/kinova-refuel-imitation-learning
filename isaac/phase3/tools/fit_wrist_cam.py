"""Laptop: wrist colour camera fit from ArUco corners in the real frames (tags 1 and 2) + FK + hand-eye.
Models: (a) centred principal point, f; (b) f + free principal point; (c) centred principal point, f + a small
rotation of the optical frame about its x / y axes (= hand-eye rotation error). Pixel units: 320x240."""
import os
import sys, json, cv2, numpy as np, fk
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
D = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
f = fk.FK(sys.argv[1]); Q = np.load(D + '/data.npz')['qpos']
DIC = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); PAR = cv2.aruco.DetectorParameters_create()
def tag_corners(tid):
    if tid == 1:
        c = np.array([0.4232, -0.1716, 0.1554]); s = 0.020; Rt = R.from_euler('z', -117.5, degrees=True).as_matrix()
    else:
        c = np.array([0.647, -0.161, 0.344]) + [0.085, 0.13, 0.12]; s = 0.02505
        Rt = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    return c + np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]]) @ Rt.T
obs = []
for i in range(0, len(Q), 5):
    cs, ids, _ = cv2.aruco.detectMarkers(cv2.imread(f'{D}/wrist/{i:06d}.jpg'), DIC, parameters=PAR)
    if ids is None: continue
    for c, t in zip(cs, ids.ravel()):
        if t in (1, 2) and not (t == 1 and i > 690): obs.append((i, int(t), c.reshape(4, 2)))
Tcam = {i: fk.cam_optical(f, Q[i, :6]) for i in set(o[0] for o in obs)}
def proj(fx, cx, cy, rx, ry, i, P):
    T = Tcam[i] @ np.r_[np.c_[R.from_euler('xyz', [rx, ry, 0], degrees=True).as_matrix(), np.zeros(3)], [[0, 0, 0, 1]]]
    Ti = np.linalg.inv(T); pc = P @ Ti[:3, :3].T + Ti[:3, 3]
    return np.c_[fx * pc[:, 0] / pc[:, 2] + cx, fx * pc[:, 1] / pc[:, 2] + cy]
MODELS = {'a_centred': lambda p: (p[0], 160, 120, 0, 0), 'b_free_pp': lambda p: (p[0], p[1], p[2], 0, 0),
          'c_rotation': lambda p: (p[0], 160, 120, p[1], p[2])}
X0 = {'a_centred': [200], 'b_free_pp': [200, 160, 120], 'c_rotation': [200, 0, 0]}
out = {}
for name, mk in MODELS.items():
    for sel in [(1,), (2,), (1, 2)]:
        res = lambda p: np.concatenate([(proj(*mk(p), i, tag_corners(t)) - c).ravel() for i, t, c in obs if t in sel])
        r = least_squares(res, X0[name])
        e = np.linalg.norm(res(r.x).reshape(-1, 2), axis=1)
        out[f'{name} tags{sel}'] = {'params': np.round(r.x, 3).tolist(), 'median_px': round(float(np.median(e)), 2)}
        print(f'{name:10s} tags {str(sel):7s} params {np.round(r.x, 3)} median {np.median(e):.2f} px')
json.dump(out, open('wrist_cam_fit.json', 'w'), indent=1)
