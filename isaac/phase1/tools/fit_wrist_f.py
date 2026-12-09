"""Fit the wrist colour focal length (320x240) from ArUco corners in real frames + FK + hand-eye + known tag poses."""
import os
import cv2, numpy as np, fk, sys
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
D = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
f = fk.FK(sys.argv[1]); Q = np.load(D + '/data.npz')['qpos']
DIC = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); PAR = cv2.aruco.DetectorParameters_create()
def tag_corners(tid):
    if tid == 1:   # cap tag: flat, face up, centre + yaw from the team localize step
        c = np.array([0.4232, -0.1716, 0.1554]); yaw = np.radians(-117.5); s = 0.020
        Rt = R.from_euler('z', yaw).as_matrix()
    else:          # dock tag: port entry - (0.13 right, -0.12 down, 0.085 out); facing -x
        c = np.array([0.647, -0.161, 0.344]) + [0.085, 0.13, 0.12]; s = 0.02505
        Rt = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # columns: tag x=-y, y=+z, z=-x
    loc = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])   # OpenCV corner order TL TR BR BL
    return c + loc @ Rt.T
obs = []
for i in range(0, len(Q), 5):
    im = cv2.imread(f'{D}/wrist/{i:06d}.jpg'); cs, ids, _ = cv2.aruco.detectMarkers(im, DIC, parameters=PAR)
    if ids is None: continue
    for c, t in zip(cs, ids.ravel()):
        if t in (1, 2) and not (t == 1 and i > 690):   # cap moves after the grasp
            obs.append((i, t, c.reshape(4, 2)))
print('observations', len(obs), 'tag1', sum(o[1] == 1 for o in obs), 'tag2', sum(o[1] == 2 for o in obs))
def proj(p, i, P):
    T = fk.cam_optical(f, Q[i, :6]); Tinv = np.linalg.inv(T)
    pc = (Tinv[:3, :3] @ P.T).T + Tinv[:3, 3]
    return np.c_[p[0] * pc[:, 0] / pc[:, 2] + p[1], p[0] * pc[:, 1] / pc[:, 2] + p[2]]
def res(p, sel):
    return np.concatenate([(proj(p, i, tag_corners(t)) - c).ravel() for i, t, c in obs if t in sel])
for sel in [(1,), (2,), (1, 2)]:
    r = least_squares(res, [200, 160, 120], args=(sel,))
    e = np.abs(res(r.x, sel)).reshape(-1, 2)
    print(sel, 'f cx cy', r.x.round(1), 'median px err', np.median(np.linalg.norm(e, axis=1)).round(2),
          'HFOV %.1f VFOV %.1f' % (2 * np.degrees(np.arctan(160 / r.x[0])), 2 * np.degrees(np.arctan(120 / r.x[0]))))
r = least_squares(res, [200, 160, 120], args=((1, 2),), x_scale=1)
for fx in [r.x[0], 168.5, 216.5]:
    e = np.linalg.norm(np.abs(res([fx, 160, 120], (1, 2))).reshape(-1, 2), axis=1)
    print('f %.1f centred: median err %.1f px' % (fx, np.median(e)))
for sel in [(1,), (2,), (1, 2)]:
    r = least_squares(lambda p: res([p[0], 160, 120], sel), [200])
    e = np.linalg.norm(res([r.x[0], 160, 120], sel).reshape(-1, 2), axis=1)
    print(sel, 'centred-pp f %.1f (640: %.1f) HFOV %.1f VFOV %.1f median err %.1f px' % (r.x[0], 2 * r.x[0],
          2 * np.degrees(np.arctan(160 / r.x[0])), 2 * np.degrees(np.arctan(120 / r.x[0])), np.median(e)))
