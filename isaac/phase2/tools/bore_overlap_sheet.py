"""Laptop: cap collider vs lock collider cross-sections at the END pose of the +5 mm lateral insertion case, lock as
a static triangle mesh (before) vs static SDF (after). -> sheets/bore_contact_before_after.png"""
import sys, json, os, numpy as np, cv2, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bore_sections import section_of, px_of
P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'phase1')
col = np.load(sys.argv[1]); cfg = yaml.safe_load(open(f'{P1}/scene_cfg.yaml')); P = np.array(cfg['dock']['port_entry'])
cvv, cff = col['cap_v'], col['cap_f']; M0 = col['cap_M']            # cap collider in world at the BUILD pose
T0 = np.eye(4); T0[:3, :3] = M0[:3, :3].T; T0[:3, 3] = M0[3, :3]
cap_local = (cvv - T0[:3, 3]) @ T0[:3, :3]                         # back to the cap frame
panels = []
for label, fn in [('lock = static triangle mesh (before)', sys.argv[2]), ('lock = static SDF (after)', sys.argv[3])]:
    rep = json.load(open(fn)); case = [c for c in rep['cases'] if c['lateral_mm'] == 5.0][0]
    T = np.array(case['cap_pose_end']['T']); capw = cap_local @ T[:3, :3].T + T[:3, 3]
    for depth in [20.0, 35.0]:
        img = np.full((600, 600, 3), 255, np.uint8); x0 = P[0] + depth / 1000
        for s0, s1 in section_of(col['lock_v'], col['lock_f'], x0): cv2.line(img, px_of(s0, P), px_of(s1, P), (0, 0, 0), 2)
        for s0, s1 in section_of(capw, cff, x0): cv2.line(img, px_of(s0, P), px_of(s1, P), (0, 0, 255), 2)
        cv2.drawMarker(img, (300, 300), (0, 160, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(img, label, (8, 22), 0, 0.55, (0, 0, 0), 1)
        cv2.putText(img, f'+5 mm case, end pose: {case["outcome"]} at {case["depth_mm"]} mm; section {depth:.0f} mm in', (8, 44), 0, 0.45, (0, 0, 0), 1)
        cv2.putText(img, 'black: lock collider  red: cap collider', (8, 590), 0, 0.5, (90, 90, 90), 1)
        panels.append(img)
cv2.imwrite(f'{P1}/sheets/bore_contact_before_after.png', np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))
print('ok')
