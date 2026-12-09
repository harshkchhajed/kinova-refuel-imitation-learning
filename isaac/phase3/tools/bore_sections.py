"""Laptop: cross-sections of the lock COLLIDER as built (world coords from tools/export_colliders.py) at several
depths behind the port entry, with the cap body circle (r 30 mm) + lug drawn at the start offsets of the lateral
test, and a circle fit of the bore wall (centre vs the configured port entry). -> sheets/bore_sections.png
    python3 bore_sections.py colliders.npz"""
import sys, json, os
import numpy as np, cv2, yaml

P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'phase1')


def section_of(V, Fc, x0):
    """Segments where the mesh (world coords) crosses the plane x = x0."""
    a, b, c = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    sd = np.c_[a[:, 0], b[:, 0], c[:, 0]] - x0
    m = (sd.min(1) < 0) & (sd.max(1) > 0)
    segs = []
    for tri, s in zip(np.stack([a, b, c], 1)[m], sd[m]):
        pts = [tri[i] + s[i] / (s[i] - s[j]) * (tri[j] - tri[i]) for i, j in [(0, 1), (1, 2), (2, 0)] if s[i] * s[j] < 0]
        if len(pts) == 2: segs.append(pts)
    return np.array(segs)


def px_of(p, P, S=6.0, C=300):
    """world (y, z) -> image px; image right = world -y (as seen from the robot), up = +z."""
    return (int(C - (p[1] - P[1]) * 1000 * S), int(C - (p[2] - P[2]) * 1000 * S))


if __name__ == '__main__':
    d = np.load(sys.argv[1]); cfg = yaml.safe_load(open(f'{P1}/scene_cfg.yaml'))
    P = np.array(cfg['dock']['port_entry']); V = d['lock_v']; Fc = d['lock_f']
    panels, stats = [], {}
    for depth in [1.0, 10.0, 30.0, 42.0, 50.0, 58.0]:
        img = np.full((600, 600, 3), 255, np.uint8)
        inner = []
        for s0, s1 in section_of(V, Fc, P[0] + depth / 1000):
            cv2.line(img, px_of(s0, P), px_of(s1, P), (0, 0, 0), 2)
            inner += [q[1:] for q in (s0, s1) if np.hypot(q[1] - P[1], q[2] - P[2]) < 0.0345]
        if len(inner) > 10:
            A = np.c_[2 * np.array(inner), np.ones(len(inner))]; bv = (np.array(inner) ** 2).sum(1)
            cy, cz, k = np.linalg.lstsq(A, bv, rcond=None)[0]
            stats[depth] = {'bore_centre_dy_mm': round((cy - P[1]) * 1000, 2), 'bore_centre_dz_mm': round((cz - P[2]) * 1000, 2),
                            'bore_r_mm': round(float(np.sqrt(k + cy ** 2 + cz ** 2)) * 1000, 2)}
        for off, col in [(+5, (0, 0, 255)), (-10, (255, 0, 0))]:
            cen = P + np.array([0, off / 1000, 0])
            cv2.circle(img, px_of(cen, P), int(30 * 6.0), col, 1)
            lug = [[cen[1] + 0.00776, cen[2] + 0.030], [cen[1] - 0.00776, cen[2] + 0.030],
                   [cen[1] - 0.00776, cen[2] + 0.0365], [cen[1] + 0.00776, cen[2] + 0.0365]]
            cv2.polylines(img, [np.array([px_of([0, q[0], q[1]], P) for q in lug])], True, col, 1)
        cv2.drawMarker(img, (300, 300), (0, 160, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(img, f'lock collider at {depth:.0f} mm behind the entry', (8, 22), 0, 0.55, (0, 0, 0), 1)
        cv2.putText(img, 'red: cap start +5 mm (world +y)  blue: -10 mm', (8, 44), 0, 0.5, (0, 0, 0), 1)
        cv2.putText(img, 'seen from the robot: image right = world -y', (8, 590), 0, 0.5, (90, 90, 90), 1)
        panels.append(img)
    cv2.imwrite(f'{P1}/sheets/bore_sections.png', np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))
    json.dump(stats, open(f'{P1}/sheets/bore_sections_fit.json', 'w'), indent=1)
    print(json.dumps(stats))
