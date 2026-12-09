"""Laptop: detect ArUco tags in real vs sim wrist frames at the 4 moments (320x240) and compare centre / size."""
import os, sys, cv2, numpy as np, yaml, json
P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'phase1'); REAL = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
ver = sys.argv[1] if len(sys.argv) > 1 else 'v0_real'
cfg = yaml.safe_load(open(f'{P1}/scene_cfg.yaml'))
D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); PR = cv2.aruco.DetectorParameters_create()
def det(img):
    c, ids, _ = cv2.aruco.detectMarkers(img, D, parameters=PR)
    return {} if ids is None else {int(i): cc.reshape(4, 2) for i, cc in zip(ids.ravel(), c)}
rows = {}
for m, mc in cfg['moments'].items():
    r = det(cv2.imread(f'{REAL}/wrist/{mc["frame"]:06d}.jpg'))
    s = det(cv2.imread(f'{P1}/out/{ver}/render/{m}_wrist.jpg'))     # recorder output (INTER_LINEAR, JPEG q90)
    for t in sorted(set(r) | set(s)):
        if t in r and t in s:
            side = lambda c: np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))
            rows[f'{m} tag{t}'] = {'centre_offset_px': round(float(np.linalg.norm(r[t].mean(0) - s[t].mean(0))), 1),
                                   'real_centre': r[t].mean(0).round(1).tolist(), 'sim_centre': s[t].mean(0).round(1).tolist(),
                                   'size_ratio_sim_over_real': round(float(side(s[t]) / side(r[t])), 3)}
        else:
            rows[f'{m} tag{t}'] = 'only in ' + ('real' if t in r else 'sim')
print(json.dumps(rows, indent=1))
