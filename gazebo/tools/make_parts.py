#!/usr/bin/env python3
"""Real refuel parts from the CAD STLs (2026-12-05) -> sim meshes in part frames + measured sizes.

    python3 tools/make_parts.py ~/Downloads        # reads the 4 'Fuel Line*.STL', writes models/fuel_parts/

STL units are mm. Cap STLs: axis along +y, square head at y = 0, plug tip (with the bayonet lug) at y = 200, side arm
along +z, lug along -z. Lock STLs: bore along z, entry at the top (z = 85), keyway towards +y.
Output frames (mm, scaled 0.001 in the SDF):
  cap_N.stl   origin at the plug-tip centre, +z up the axis to the head, side arm +x, lug -x
  lock_N.stl  origin at the entry centre, +z out of the port (towards the robot), +y = keyway (up), +x right
Pairing by bore: Fuel Line2 (d 60) -> Lock2 (bore d 63.6), Cap_3 (d 80) -> Lock (bore d 83).
"""
import json
import os
import struct
import sys

import numpy as np

FILES = {'cap_1': 'Fuel Line2.STL', 'cap_3': 'Fuel Line Cap_3.STL',
         'lock_2': 'Fuel Line Lock2.STL', 'lock_4': 'Fuel Line Lock.STL'}
DT = np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')])


def load(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    if len(b) != 84 + 50 * n:
        raise ValueError(f'{path}: not a binary STL')
    return np.frombuffer(b[84:], dtype=DT, count=n)['v'].reshape(-1, 3, 3).astype(float)


def save(path, tris, name):
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    out = np.zeros(len(tris), dtype=DT)
    out['n'], out['v'] = nrm, tris.reshape(-1, 9)
    with open(path, 'wb') as fh:
        fh.write(name.encode()[:80].ljust(80, b' ') + struct.pack('<I', len(tris)) + out.tobytes())


def cap(t):
    v = t.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    face = v[np.abs(v[:, 1] - lo[1]) < 0.01]                     # square head face: centred on the axis
    xc, zc = (face[:, 0].min() + face[:, 0].max()) / 2, (face[:, 2].min() + face[:, 2].max()) / 2
    r = (hi[0] - lo[0]) / 2                                      # body diameter = the part's x extent
    q = np.stack([v[:, 2] - zc, -(v[:, 0] - xc), hi[1] - v[:, 1]], 1)      # -> cap frame
    head = q[q[:, 2] > hi[1] - 1.0]
    arm = q[q[:, 0] > r + 0.5]
    lug = q[q[:, 0] < -r - 0.5]
    dims = {'length': hi[1] - lo[1], 'body_r': r, 'head_w': head[:, 1].max() - head[:, 1].min(),
            'head_len': v[np.abs(v[:, 0] - xc) > r - 0.5][:, 1].min() - lo[1],   # body (full d) starts here
            'arm_r': (arm[:, 2].max() - arm[:, 2].min()) / 2, 'arm_z': (arm[:, 2].max() + arm[:, 2].min()) / 2,
            'arm_out': arm[:, 0].max(), 'lug_w': lug[:, 1].max() - lug[:, 1].min(), 'lug_len': lug[:, 2].max(),
            'lug_out': -lug[:, 0].min(), 'volume_cm3': vol(t) / 1000}
    return q.reshape(-1, 3, 3), dims


def lock(t):
    v = t.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    mid = section(t, 50.0)                                       # plane cut through the plain sleeve
    cx, cy = (mid[:, 0].min() + mid[:, 0].max()) / 2, (mid[:, 1].min() + mid[:, 1].max()) / 2
    for _ in range(3):                  # centre = circle fit of the bore wall (the keyway notch biases a bbox ~1 mm)
        rr = np.hypot(mid[:, 0] - cx, mid[:, 1] - cy)
        b = mid[rr < rr.min() + 1.5]
        A = np.column_stack([2 * b[:, :2], np.ones(len(b))])
        cx, cy = np.linalg.lstsq(A, (b[:, :2] ** 2).sum(1), rcond=None)[0][:2]
    rr = np.hypot(mid[:, 0] - cx, mid[:, 1] - cy)
    q = np.stack([v[:, 0] - cx, v[:, 1] - cy, v[:, 2] - hi[2]], 1)
    dims = {'length': hi[2] - lo[2], 'bore_r': rr.min(), 'wall_r': rr.max(),
            'outer_x': [lo[0] - cx, hi[0] - cx], 'outer_y': [lo[1] - cy, hi[1] - cy]}
    return q.reshape(-1, 3, 3), dims


def section(t, h):
    """Points where the triangle edges cross the plane z = h."""
    pts = []
    for tri in t:
        d = tri[:, 2] - h
        for i in range(3):
            j = (i + 1) % 3
            if d[i] * d[j] < 0:
                pts.append(tri[i] + d[i] / (d[i] - d[j]) * (tri[j] - tri[i]))
    return np.array(pts)


def vol(t):
    return float(np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def main():
    src = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/Downloads')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'fuel_parts')
    os.makedirs(os.path.join(out, 'meshes'), exist_ok=True)
    info = {}
    for name, fname in FILES.items():
        t = load(os.path.join(src, fname))
        q, dims = (cap if name.startswith('cap') else lock)(t)
        save(os.path.join(out, 'meshes', name + '.stl'), q, name)
        info[name] = {'source': fname, **{k: (np.round(v, 2).tolist() if isinstance(v, list) else round(float(v), 2))
                                          for k, v in dims.items()}}
        print(name, info[name])
    with open(os.path.join(out, 'parts.json'), 'w') as fh:
        json.dump(info, fh, indent=1)


if __name__ == '__main__':
    main()
