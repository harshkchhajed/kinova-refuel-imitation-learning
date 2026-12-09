"""Laptop: weld + refine the fuel-part OBJs (mm) for PhysX.
The CAD exports are triangle soup (no shared vertices). Here: weld at 1 um, drop degenerate / duplicate faces,
check that every edge has exactly 2 faces (closed, manifold), then conforming longest-edge refinement (red/green
splits on marked edges) until no edge is longer than L mm. Writes assets/meshes/<name>_w.obj + a stats json."""
import json, os, sys
import numpy as np
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'cad') if len(sys.argv) < 2 else sys.argv[1]   # copies of $REFUEL_ASSETS/fuel_parts (not included)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'meshes')
TARGET = {'cap_1': 3.0, 'cap_3': 3.0, 'lock_2': 2.0, 'lock_4': 2.0}
USED = {'cap_1': 'weld', 'cap_3': 'weld', 'lock_2': 'w', 'lock_4': 'w'}   # caps: welded only (SDF); locks: welded + refined


def read(p):
    v, f = [], []
    for l in open(p):
        if l.startswith('v '): v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('f '): f.append([int(x.split('/')[0]) - 1 for x in l.split()[1:4]])
    return np.array(v), np.array(f)


def weld(v, f):
    key = np.round(v * 1000).astype(np.int64)                    # 1 um grid (v in mm)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return u / 1000.0, f[np.sort(keep)]


def edge_use(f):
    e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return {int(k): int(n) for k, n in zip(*np.unique(c, return_counts=True))}


def refine(v, f, L):
    v = list(map(tuple, v)); f = f.tolist()
    for it in range(40):
        V = np.array(v); F = np.array(f)
        e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
        e = np.unique(e, axis=0)
        long_e = e[np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) > L]
        if not len(long_e): return V, F, it
        mid = {}
        for a, b in long_e:
            mid[(a, b)] = len(v); v.append(tuple((V[a] + V[b]) / 2))
        m = lambda a, b: mid.get((min(a, b), max(a, b)))
        nf = []
        for a, b, c in f:
            k = [m(a, b), m(b, c), m(c, a)]
            n = sum(x is not None for x in k)
            if n == 0: nf.append([a, b, c]); continue
            # rotate so the pattern is canonical
            for _ in range(3):
                if n == 1 and k[0] is not None: break
                if n == 2 and k[2] is None: break
                if n == 3: break
                a, b, c = b, c, a; k = [m(a, b), m(b, c), m(c, a)]
            if n == 1:
                nf += [[a, k[0], c], [k[0], b, c]]
            elif n == 2:
                nf += [[k[0], b, k[1]], [a, k[0], k[1]], [a, k[1], c]]
            else:
                nf += [[a, k[0], k[2]], [k[0], b, k[1]], [k[2], k[1], c], [k[0], k[1], k[2]]]
        f = nf
    raise RuntimeError('refine did not converge')


if __name__ == '__main__':
    stats = {}
    os.makedirs(OUT, exist_ok=True)
    for name, L in TARGET.items():
        if not os.path.exists(os.path.join(SRC, name + '.obj')):
            print('skip', name, '(no CAD)'); continue
        v0, f0 = read(os.path.join(SRC, name + '.obj'))
        v, f = weld(v0, f0)
        st = {'raw_vertices': len(v0), 'raw_faces': len(f0), 'welded_vertices': len(v), 'welded_faces': len(f),
              'edge_face_counts_after_weld': edge_use(f)}
        if USED[name] == 'weld':
          with open(os.path.join(OUT, name + '_weld.obj'), 'w') as fo:      # welded only (closed, CAD triangles)
            fo.write(f'# {name}: welded (1 um), not refined, by tools/prep_meshes.py; mm\n')
            fo.writelines('v %.5f %.5f %.5f\n' % tuple(p) for p in v)
            fo.writelines('f %d %d %d\n' % tuple(t + 1) for t in f)
        v, f, it = refine(v, f, L)
        el = np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2)
        st.update({'target_edge_mm': L, 'refine_passes': it, 'vertices': len(v), 'faces': len(f),
                   'max_edge_mm': round(float(el.max()), 3), 'edge_face_counts': edge_use(f),
                   'closed_manifold': set(edge_use(f)) == {2}})
        if USED[name] == 'w':
          with open(os.path.join(OUT, name + '_w.obj'), 'w') as fo:
            fo.write(f'# {name}: welded (1 um) + refined to edges <= {L} mm by tools/prep_meshes.py; mm, same frame as the CAD export\n')
            fo.writelines('v %.5f %.5f %.5f\n' % tuple(p) for p in v)
            fo.writelines('f %d %d %d\n' % tuple(t + 1) for t in f)
        stats[name] = st
        print(name, json.dumps(st))
    json.dump(stats, open(os.path.join(OUT, 'mesh_stats.json'), 'w'), indent=1)
