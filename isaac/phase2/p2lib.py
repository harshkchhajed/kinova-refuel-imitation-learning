"""Phase 2 helpers without Isaac: the real step timeline, residual replay, fast URDF FK / IK, cap metrics.

The expert copies real_team_001: the non-contact steps replay the real measured joints plus a smooth residual that
moves the end of the step onto a sim target (IK seeded from the real frame, so the arm stays on the real branch);
the contact steps (align, insert, lock, release) are closed loops on the measured joints and the true cap pose."""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = [f'joint_{i}' for i in range(1, 7)]

# real_team_001 step windows in recorded frames [start, end) (10 Hz). From meta.json labels.steps durations, placed on
# the motion seen in qpos (tools/real_steps.py prints the evidence): search 0.2-45.7 s, localize -57.2, servo -67.9,
# approach (move 683-727) -72.7, close (gripper 727-750) + lift (750-791) -79.3, then 1.6 s idle before the recorder's
# 'carry' mark at 809 (real grip_gate 0.0 s), grasp_home (move 811-856), carry (858-908), align (913-1037 + small
# corrections) -106.1, insert (stepwise 1043-1516) -153.1, lock 1531-1561 (joint_6 +30 deg in 3.0 s),
# release (open 1562-1566, back out 1568-1615), lock_home (1619-1664).
REAL_STEPS = [('search', 1, 457), ('localize', 457, 572), ('servo', 572, 680), ('approach', 680, 727),
              ('close_and_lift', 727, 793), ('grip_gate', 793, 809), ('grasp_home', 809, 858), ('carry', 858, 909),
              ('align', 909, 1061), ('insert', 1061, 1531), ('lock', 1531, 1561), ('release', 1561, 1619),
              ('lock_home', 1619, 1665)]
# the recorder's coarse phases (data.npz 'phases'), same names and indices as real_team_001
PHASES = ['none', 'pick', 'carry', 'insert', 'lock', 'release']
STEP_PHASE = {'open_gripper': 'none', 'search': 'pick', 'localize': 'pick', 'servo': 'pick', 'approach': 'pick',
              'close_and_lift': 'pick', 'grip_gate': 'pick', 'grasp_home': 'carry', 'carry': 'carry',
              'align': 'insert', 'insert': 'insert', 'lock': 'lock', 'release': 'release', 'lock_home': 'release'}
REAL_FRAMES = {'pregrasp': 680, 'grasp': 727, 'lift_end': 793, 'carry_end': 909, 'align_move_end': 1037,
               'standoff': 1061, 'insert_end': 1531, 'release_open_end': 1568, 'backout_end': 1615}


def real_steps_seconds():
    return {n: (b - a) / 10.0 for n, a, b in REAL_STEPS}


def smoothstep(x):
    """Minimum-jerk 0..1 profile."""
    x = np.clip(x, 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def residual_replay(Qr, a, b, q_start, q_end, w_end=None):
    """Arm commands for the ticks that produce frames a..b-1 (one per tick): the real joints Qr[i] plus a residual
    blending (min-jerk) from (q_start - Qr[a]) to (q_end - Qr[b-1]). The first command equals q_start, the last q_end.
    w_end: frame where the residual reaches its end value (default b-1). Returns (b-a, 6)."""
    i = np.arange(a, b)
    e = (b - 1) if w_end is None else w_end
    w = smoothstep((i - a) / max(e - a, 1))
    d0 = np.asarray(q_start) - Qr[a, :6]
    d1 = np.asarray(q_end) - Qr[b - 1, :6]
    return Qr[i, :6] + (1 - w)[:, None] * d0 + w[:, None] * d1


# ------------------------------------------------------------------ fast FK / IK (URDF, numpy, no scipy per call)
def _rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class Chain:
    """Serial chain base_link -> link from the URDF (fixed origins precomputed)."""

    def __init__(self, urdf, link):
        root = ET.parse(urdf).getroot()
        js = {}
        for j in root.findall('joint'):
            o = j.find('origin'); ax = j.find('axis')
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = R.from_euler('xyz', [float(x) for x in o.get('rpy', '0 0 0').split()]).as_matrix()
                T[:3, 3] = [float(x) for x in o.get('xyz', '0 0 0').split()]
            js[j.find('child').get('link')] = (j.get('name'), j.get('type'), j.find('parent').get('link'), T,
                                               np.array([float(x) for x in ax.get('xyz').split()]) if ax is not None else None)
        chain = []
        while link in js:
            chain.append(js[link]); link = js[link][2]
        self.chain = list(reversed(chain))

    def fk(self, q6):
        q = dict(zip(ARM, q6)); T = np.eye(4)
        for name, typ, _, To, ax in self.chain:
            T = T @ To
            if typ in ('revolute', 'continuous') and name in q:
                Tj = np.eye(4); Tj[:3, :3] = _rot(ax, q[name]); T = T @ Tj
        return T


def rotvec(Rm):
    return R.from_matrix(Rm).as_rotvec()


def pose_err(T_des, T):
    """6-vector: position error, rotation error (rotation vector of T_des R^T), base frame."""
    return np.r_[T_des[:3, 3] - T[:3, 3], rotvec(T_des[:3, :3] @ T[:3, :3].T)]


def jac(chain, q, T0=None, h=1e-6):
    T0 = chain.fk(q) if T0 is None else T0
    J = np.zeros((6, 6))
    for i in range(6):
        dq = np.array(q, float); dq[i] += h; T1 = chain.fk(dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / h
        J[3:, i] = rotvec(T1[:3, :3] @ T0[:3, :3].T) / h
    return J


def ik(chain, T_des, q0, iters=100, tol_p=1e-6, tol_r=1e-5):
    """Damped least squares from seed q0 (stays on the seed's branch). Returns q, position error m."""
    q = np.array(q0, float)
    for _ in range(iters):
        T = chain.fk(q); e = pose_err(T_des, T)
        if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
            break
        J = jac(chain, q, T)
        q += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    e = pose_err(T_des, chain.fk(q))
    return q, float(np.linalg.norm(e[:3]))


def trans(v):
    T = np.eye(4); T[:3, 3] = v; return T


# ------------------------------------------------------------------ cap / port metrics
def port_frame(cfg):
    """P = port entry, U = unit axis INTO the dock (base frame)."""
    dc = cfg['dock']
    P = np.array(dc['port_entry'], float)
    U = R.from_euler('z', dc.get('yaw_deg', 0.0), degrees=True).as_matrix() @ np.array([1.0, 0, 0])
    return P, U


def cap_target(P, U, depth):
    """Cap pose with its tip `depth` m into the port (negative = outside), cap z (tip -> head) = -U, cap +x (side arm,
    opposite the lug) down, lug up the keyway (phase 1 push_check convention)."""
    cz = -U; cx = np.array([0, 0, -1.0]); Rc = np.c_[cx, np.cross(cz, cx), cz]
    T = np.eye(4); T[:3, :3] = Rc; T[:3, 3] = P + depth * U
    return T


def tip_metrics(Tc, P, U):
    """depth (m, + = inside), lateral tip offset from the axis (m), cap-axis tilt vs the port axis (deg)."""
    d = Tc[:3, 3] - P
    depth = float(d @ U)
    lat = float(np.linalg.norm(d - depth * U))
    tilt = float(np.degrees(np.arccos(np.clip(-Tc[:3, 2] @ U, -1, 1))))
    return depth, lat, tilt


def turn_about(T0, T1, U):
    """Rotation of a body from T0 to T1 about the axis U (deg, right-handed about U)."""
    return float(np.degrees(rotvec(T1[:3, :3] @ T0[:3, :3].T) @ U))


def offset_capframe(T_rel_ref, T_rel):
    """In-hand pose T_rel (cap in end_effector_link) relative to a reference, expressed in the CAP frame:
    translation mm + rotation vector deg (same convention as scene_cfg cap.in_hand offsets)."""
    D = np.linalg.inv(T_rel_ref) @ T_rel
    return np.r_[D[:3, 3] * 1000, np.degrees(rotvec(D[:3, :3]))]


def load_real(path=None):
    path = path or os.path.join(HERE, 'real_ref')
    d = np.load(os.path.join(path, 'data.npz'))
    return {k: d[k] for k in d.files}, json.load(open(os.path.join(path, 'meta.json')))


HEAD_POINT = np.array([0.0, 0.0, 0.170, 1.0])     # cap frame: centre of the grasped head block (z 140-200 mm)


def inhand_drift(T_ref, T_rel):
    """In-hand change between two cap-in-hand poses: grasp point (head centre) mm, rotation deg, tip (cap origin) mm."""
    head = float(np.linalg.norm((T_rel @ HEAD_POINT)[:3] - (T_ref @ HEAD_POINT)[:3]) * 1000)
    rot = float(np.degrees(np.linalg.norm(rotvec(T_ref[:3, :3].T @ T_rel[:3, :3]))))
    tip = float(np.linalg.norm(T_rel[:3, 3] - T_ref[:3, 3]) * 1000)
    return [head, rot, tip]


def draw_bias(rng, U):
    """Uniform per episode: lateral y, z +-1.0 mm and axial +-0.5 mm (port frame: x = U into the dock, z up), tilt
    +-0.5 deg about a uniform direction perpendicular to U, roll +-0.5 deg about U."""
    ax, ly, lz = rng.uniform(-0.5, 0.5), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
    tilt, phi, roll = rng.uniform(-0.5, 0.5), rng.uniform(0, 2 * np.pi), rng.uniform(-0.5, 0.5)
    ey = np.cross([0, 0, 1.0], U); ey /= np.linalg.norm(ey); ez = np.cross(U, ey)
    Rb = R.from_rotvec(np.radians(tilt) * (np.cos(phi) * ey + np.sin(phi) * ez)) * R.from_rotvec(np.radians(roll) * U)
    B = np.eye(4); B[:3, :3] = Rb.as_matrix(); B[:3, 3] = (ax * U + ly * ey + lz * ez) * 1e-3
    return B, {'axial_mm': round(ax, 3), 'lateral_y_mm': round(ly, 3), 'lateral_z_mm': round(lz, 3),
               'tilt_deg': round(tilt, 3), 'tilt_dir_deg': round(float(np.degrees(phi)), 1), 'roll_deg': round(roll, 3),
               'frame': 'port: x = into the dock, y = z_world x x, z = x x y'}


def read_stl(path):
    """Binary STL -> (N, 3) vertices (metres as in the URDF meshes)."""
    b = open(path, 'rb').read(); n = int(np.frombuffer(b[80:84], np.uint32)[0])
    d = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    return d['v'].reshape(-1, 3).astype(float)


class FingerTips:
    """Lowest point of the two distal finger links in the CAP frame for a hand pose (URDF FK incl. the finger mimics,
    URDF meshes). dev5 diagnosis: the real grasp joints put the closed fingertips 2-3 mm below the head block
    (cap z 140 mm, where the 30 mm flange starts), so the fingers close onto the flange and press the cap into the table."""

    def __init__(self, urdf, mesh_dir):
        import fk as fkm
        self.F = fkm.FK(urdf)
        self.M = {k: read_stl(os.path.join(mesh_dir, k + '.STL'))[::7] for k in ('right_finger_dist_link', 'left_finger_dist_link')}

    def lowest_capz(self, q6, T_cap, g=0.70):
        jq = dict(zip(ARM, q6)); jq.update(right_finger_bottom_joint=g, left_finger_bottom_joint=g,
                                          right_finger_tip_joint=-0.276 * g - 0.1, left_finger_tip_joint=-0.276 * g - 0.1)
        Ti = np.linalg.inv(T_cap); z = []
        for k, V in self.M.items():
            P = np.c_[V, np.ones(len(V))] @ (Ti @ self.F.link(k, jq)).T
            z.append(P[:, 2].min())
        return float(min(z))
