#!/usr/bin/env python3
"""Sim episode vs real_team_001, side by side: data.npz keys / dtypes / shapes, phases, meta.json fields, image
counts, image size and channels, JPEG quantisation tables (same tables = same encoder quality), t spacing.

    python3 tools/format_check.py SIM_EPISODE_DIR [REAL_EPISODE_DIR] [--json OUT]"""
import argparse
import json
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('sim')
ap.add_argument('real', nargs='?', default=os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set'))
ap.add_argument('--json')
ap.add_argument('--no-images', action='store_true', help='physics-only dev episodes: skip the image checks')
a = ap.parse_args()


def load(d):
    z = np.load(os.path.join(d, 'data.npz'))
    return {k: z[k] for k in z.files}, json.load(open(os.path.join(d, 'meta.json')))


def jpgs(d, cam):
    p = os.path.join(d, cam)
    return sorted(f for f in os.listdir(p) if f.endswith('.jpg')) if os.path.isdir(p) else []


S, Sm = load(a.sim); Rr, Rm = load(a.real)
rows, ok = [], True


def check(name, cond, detail):
    global ok
    ok &= bool(cond); rows.append((name, 'OK' if cond else 'FAIL', detail))


for k in Rr:
    if k not in S:
        check(f'npz {k}', False, 'missing in sim'); continue
    same = S[k].dtype == Rr[k].dtype and S[k].ndim == Rr[k].ndim and S[k].shape[1:] == Rr[k].shape[1:]
    check(f'npz {k}', same, f'sim {S[k].dtype} {S[k].shape} | real {Rr[k].dtype} {Rr[k].shape}')
extra = [f'{k} {S[k].dtype} {S[k].shape}' for k in S if k not in Rr]
rows.append(('npz extra (sim)', 'INFO', ', '.join(extra) or '-'))
check('phases', list(S['phases']) == list(Rr['phases']), f'sim {list(S["phases"])} | real {list(Rr["phases"])}')
check('phase index range', S['phase'].max() < len(S['phases']), f'sim used {sorted(set(S["phase"].tolist()))}')
n = len(S['t'])
check('npz lengths equal', all(len(S[k]) == n for k in ('t', 't_sim', 'qpos', 'phase')), f'{n} frames')
dt = np.diff(S['t'])
check('t spacing 0.1 s (sim time)', np.allclose(dt, 0.1, atol=1e-6), f'sim dt {dt.min():.6f}..{dt.max():.6f} | real {np.diff(Rr["t"]).min():.3f}..{np.diff(Rr["t"]).max():.3f}')
check('t_sim increasing', np.all(np.diff(S['t_sim']) > 0), f'sim t_sim {S["t_sim"][0]:.2f}..{S["t_sim"][-1]:.2f}')
g = S['qpos'][:, 6]
rows.append(('gripper channel', 'INFO', f'sim qpos[:,6] {g.min():.3f}..{g.max():.3f} (clipped [0, 0.85]) | real {Rr["qpos"][:, 6].min():.3f}..{Rr["qpos"][:, 6].max():.3f} (raw)'))
for k in Rm:
    if k not in Sm:
        check(f'meta {k}', False, 'missing in sim'); continue
    check(f'meta {k}', type(Sm[k]) is type(Rm[k]), f'sim {json.dumps(Sm[k])[:70]} | real {json.dumps(Rm[k])[:70]}')
rows.append(('meta extra (sim)', 'INFO', ', '.join(k for k in Sm if k not in Rm) or '-'))
for k in Rm['labels']:
    check(f'labels.{k}', k in Sm['labels'], 'present' if k in Sm['labels'] else 'missing')
check('meta frames == npz', Sm['frames'] == n, f'{Sm["frames"]} vs {n}')
for cam in () if a.no_images else ('wrist', 'ext'):
    fs, fr = jpgs(a.sim, cam), jpgs(a.real, cam)
    check(f'{cam} count == frames', len(fs) == n, f'sim {len(fs)} | real {len(fr)} (real frames {Rm["frames"]})')
    check(f'{cam} names', fs[:1] == fr[:1] and fs[-1] == f'{n - 1:06d}.jpg', f'sim {fs[0]}..{fs[-1]} | real {fr[0]}..{fr[-1]}')
    im_s, im_r = Image.open(os.path.join(a.sim, cam, fs[0])), Image.open(os.path.join(a.real, cam, fr[0]))
    check(f'{cam} size/mode', (im_s.size, im_s.mode) == (im_r.size, im_r.mode), f'sim {im_s.size} {im_s.mode} | real {im_r.size} {im_r.mode}')
    qs, qr = im_s.quantization, im_r.quantization
    check(f'{cam} JPEG tables', {k: list(v) for k, v in qs.items()} == {k: list(v) for k, v in qr.items()},
          f'sim luma q[0..3] {list(qs[0])[:4]} | real {list(qr[0])[:4]}')
    check(f'{cam} chroma subsampling', im_s.layer == im_r.layer, f'sim {im_s.layer} | real {im_r.layer}')
w = max(len(r[0]) for r in rows)
for r in rows:
    print(f'{r[0]:<{w}}  {r[1]:<4}  {r[2]}')
print('FORMAT', 'OK' if ok else 'FAIL')
if a.json:
    json.dump({'sim': a.sim, 'real': a.real, 'ok': bool(ok), 'rows': rows}, open(a.json, 'w'), indent=1)
