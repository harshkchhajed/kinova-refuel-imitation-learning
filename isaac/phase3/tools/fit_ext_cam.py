"""Estimate the side (ext) webcam pose + focal length (320x240 frames) from hand-picked pixels of known 3D points
(FK of the real joint angles, cap from the team localize, dock geometry from the brief) plus one geometric prior:
the dock's cardboard panel (plane x = 0.732) shows almost edge-on, so the camera sits near that plane.
Model: pinhole, principal point at the centre, zero roll (6 unknowns: x y z yaw pitch f)."""
import os
import numpy as np, fk, sys, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
D = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
f = fk.FK(sys.argv[1]); Q = np.load(D + '/data.npz')['qpos']
L = lambda i, link: f.link(link, dict(zip(fk.ARM, Q[i, :6])))[:3, 3]
pts = [  # (3D in base_link, (u, v) in the 320x240 ext frame, what)
    (np.array([0.0, 0.0, -0.043]), (230, 219), 'robot base on the table'),
    (np.array([0.4232, -0.1716, 0.1554]), (166, 179), 'f10 cap top (tag)'),
    (np.array([0.4232, -0.1716, -0.043]), (165, 217), 'f10 cap bottom on the table'),
    (L(10, 'forearm_link') + [0, 0, 0.04], (219, 104), 'f10 elbow top'),
    (L(10, 'tool_frame'), (187, 156), 'f10 fingertips'),
    (np.array([0.732, -0.03, 0.304]), (122, 150), 'panel foot on the box top'),
    (L(1075, 'tool_frame'), (167, 148), 'f1075 fingertips (cap head)'),
    (L(1560, 'tool_frame'), (152, 146), 'f1560 fingertips (cap head)'),
]
P = np.array([p[0] for p in pts]); uv = np.array([p[1] for p in pts], float)
def rot(yaw, pitch):   # optical frame (z fwd, x right, y down) in base_link; yaw about +z from +x, pitch up
    look = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(look, [0, 0, 1]); right /= np.linalg.norm(right); down = np.cross(look, right)
    return np.c_[right, down, look]
def project(x, P):
    Rb = rot(x[3], x[4]); pc = (P - x[:3]) @ Rb
    return np.c_[160 + x[5] * pc[:, 0] / pc[:, 2], 120 + x[5] * pc[:, 1] / pc[:, 2]]
def res(x, w_prior):
    return np.r_[(project(x, P) - uv).ravel(), w_prior * (x[0] - 0.73) / 0.05]
for w in [1.0, 0.0]:   # the last one (no prior) is saved
    best = min((least_squares(res, [x0, 1.2, 0.3, np.radians(-90 + d), 0.0, f0], args=(w,))
                for x0 in [0.0, 0.4, 0.73] for d in [-30, 0, 30] for f0 in [200, 260, 320]), key=lambda r: r.cost)
    x = best.x; e = np.linalg.norm((project(x, P) - uv), axis=1)
    print('prior w=%.0f: pos %s yaw %.1f pitch %.1f f %.1f (HFOV %.1f) rms %.2f px' % (
        w, x[:3].round(3), np.degrees(x[3]), np.degrees(x[4]), x[5], 2 * np.degrees(np.arctan(160 / x[5])), np.sqrt(np.mean(e ** 2))))
    for p, ee in zip(pts, e): print('   %-30s %.1f px' % (p[2], ee))
Rb = rot(x[3], x[4])
json.dump({'f_320': x[5], 'f_640': 2 * x[5], 'hfov_deg': 2 * np.degrees(np.arctan(160 / x[5])), 'pos': x[:3].round(4).tolist(),
           'yaw_deg': np.degrees(x[3]), 'pitch_deg': np.degrees(x[4]), 'R_base_from_optical': Rb.tolist(),
           'quat_xyzw_base_from_optical': R.from_matrix(Rb).as_quat().tolist(),
           'rms_px': float(np.sqrt(np.mean(e ** 2))), 'points': [p[2] for p in pts]}, open('ext_cam_fit.json', 'w'), indent=1)
