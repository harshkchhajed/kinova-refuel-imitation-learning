"""Comparison sheets (laptop): real | sim per moment (wrist + side), and real | v0 | v1..vN per moment."""
import argparse, os, glob
import cv2, numpy as np, yaml
ap = argparse.ArgumentParser()
ap.add_argument('--phase1', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'phase1'))
ap.add_argument('--real', default=os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set'))
ap.add_argument('--versions', nargs='*', default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(os.path.join(a.phase1, 'scene_cfg.yaml')))
outd = os.path.join(a.phase1, 'sheets'); os.makedirs(outd, exist_ok=True)
W, H = 320, 240
def lab(img, t, scale=0.5):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W, 18), (0, 0, 0), -1)
    cv2.putText(img, t, (4, 13), 0, scale, (255, 255, 255), 1, cv2.LINE_AA); return img
def sim(v, m, cam):
    j = os.path.join(a.phase1, 'out', v, 'render', f'{m}_{cam}.jpg')     # recorder-identical 320x240 JPEG
    if os.path.exists(j): return cv2.imread(j)
    p = os.path.join(a.phase1, 'out', v, 'render', f'{m}_{cam}.png')
    if not os.path.exists(p): return lab(np.zeros((H, W, 3), np.uint8), f'{v}: missing')
    return cv2.resize(cv2.imread(p), (W, H), interpolation=cv2.INTER_LINEAR)
vers = a.versions or sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.phase1, 'out', 'v*')))
for m, mc in cfg['moments'].items():
    f = mc['frame']
    rw = cv2.imread(f'{a.real}/wrist/{f:06d}.jpg'); rs = cv2.imread(f'{a.real}/ext/{f:06d}.jpg')
    sheet = np.vstack([np.hstack([lab(rw, f'REAL wrist f{f}'), lab(sim('v0_real', m, 'wrist'), 'SIM v0 wrist')]),
                       np.hstack([lab(rs, f'REAL side f{f}'), lab(sim('v0_real', m, 'side'), 'SIM v0 side')])])
    cv2.imwrite(os.path.join(outd, f'{m}_real_vs_sim.png'), sheet)
    if len(vers) > 1:
        rows = []
        for cam, real in [('wrist', rw), ('side', rs), ('overview', None)]:
            first = lab(real, f'REAL {cam} f{f}') if real is not None else lab(np.full((H, W, 3), 40, np.uint8), f'{m}: overview (sim only)')
            rows.append(np.hstack([first] + [lab(sim(v, m, cam), f'{v} {cam}') for v in vers]))
        cv2.imwrite(os.path.join(outd, f'{m}_all_versions.png'), np.vstack(rows))
print('sheets in', outd, 'versions', vers)
