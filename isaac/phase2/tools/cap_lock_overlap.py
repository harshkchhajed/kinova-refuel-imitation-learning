"""Laptop: exact penetration of the cap into the lock SOLID at a given cap pose (world 4x4 from an insertion
report), using the CAD meshes: cap surface sampled densely (area-weighted), each sample tested for being inside
the closed (welded) lock mesh by ray parity, depth = distance to the lock surface. Lock pose = the one the built
USD composes (out/<v>/colliders.npz lock_M)."""
import sys, os, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from prep_meshes import read, weld
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'cad')
lv, lf = weld(*read(f'{SRC}/lock_2.obj')); cv, cf = weld(*read(f'{SRC}/cap_1.obj'))
lv, cv = lv / 1000, cv / 1000
def sample(v, f, n, rng=np.random.default_rng(0)):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(f), n, p=ar / ar.sum()); r1, r2 = rng.random(n), rng.random(n); s = np.sqrt(r1)
    return a[i] * (1 - s)[:, None] + b[i] * (s * (1 - r2))[:, None] + c[i] * (s * r2)[:, None]
A, B, C = lv[lf[:, 0]], lv[lf[:, 1]], lv[lf[:, 2]]
def inside(p):
    d = np.array([0.5773, 0.5774, 0.5775]); e1, e2 = B - A, C - A; h = np.cross(d, e2); det = (e1 * h).sum(1)
    cnt = np.zeros(len(p), int)
    for k in range(len(lf)):
        if abs(det[k]) < 1e-15: continue
        s = p - A[k]; u = (s @ h[k]) / det[k]; q = np.cross(s, e1[k]); w = (q @ d) / det[k]; t = (q @ e2[k]) / det[k]
        cnt += ((u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0))
    return cnt % 2 == 1
def dist_to_surface(p):
    ls = sample(lv, lf, 200000)
    from scipy.spatial import cKDTree
    return cKDTree(ls).query(p)[0]
col = np.load(sys.argv[1]); M = col['lock_M']                 # lock mesh frame (m) -> world, row-vector
rep = json.load(open(sys.argv[2]))
ps = sample(cv, cf, 30000)
for case in rep['cases']:
    T = np.array(case['cap_pose_end']['T'])
    pw = ps @ T[:3, :3].T + T[:3, 3]
    pl = (pw - M[3, :3]) @ np.linalg.inv(M[:3, :3])             # world -> lock mesh frame
    ins = inside(pl)
    depth = dist_to_surface(pl[ins]) * 1000 if ins.any() else np.array([0.0])
    print(json.dumps({'lateral_mm': case['lateral_mm'], 'outcome': case['outcome'], 'depth_mm': case['depth_mm'],
                      'cap_samples_inside_lock_solid': int(ins.sum()), 'max_penetration_mm': round(float(depth.max()), 2)}))
    if ins.any():
        cz_ = ps[ins][:, 2] * 1000; ang = np.degrees(np.arctan2(pl[ins][:, 1], pl[ins][:, 0])); rr = np.hypot(pl[ins][:, 0], pl[ins][:, 1]) * 1000
        part = np.where(cz_ <= 10.01, 'lug/tip', np.where(np.hypot(ps[ins][:, 0], ps[ins][:, 1]) > 0.0305, 'side arm', 'body'))
        for pp in np.unique(part):
            m = part == pp
            print('   ', pp, int(m.sum()), 'lock angle deg', np.percentile(ang[m], [5, 50, 95]).round(0).tolist(),
                  'r mm', np.percentile(rr[m], [5, 95]).round(1).tolist(), 'lock z mm', np.percentile(pl[ins][m][:, 2] * 1000, [5, 95]).round(1).tolist())
