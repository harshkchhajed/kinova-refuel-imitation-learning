"""Benchmark + episode report for the phase 3 review gate (no Isaac).

    python tools/bench_report.py [--bench out/v0_real/bench]   -> prints a markdown report, writes bench/report.json
Episodes/h = episodes saved / wall time of the group (bench/live_N.txt, split_N.txt). JPEG md5 of the fixed seed 500
(process 0 of every live group) is compared frame by frame with the N=1 run. Episode table: success, reasons, frames,
kept, push, start error, and the main draws (dock, start, in-hand, light, tags, camera, clutter)."""
import argparse, glob, hashlib, json, os, re  # noqa: E401

ap = argparse.ArgumentParser(); ap.add_argument('--bench', default='out/v0_real/bench'); a = ap.parse_args()
B = a.bench; rep = {'groups': {}, 'episodes': []}


def wall(txt, key='wall_s'):
    m = re.findall(rf'{key} (\d+)', open(txt).read()) if os.path.exists(txt) else []
    return [int(x) for x in m]


def eps(pattern):
    out = []
    for m in sorted(glob.glob(pattern + '/*/meta.json')):
        d = json.load(open(m)); out.append((os.path.dirname(m), d))
    return out


for n in (1, 2, 3):
    t = f'{B}/live_{n}.txt'; w = wall(t)
    E = eps(f'{B}/live_{n}_p*'); mem = 0
    if os.path.exists(f'{B}/live_{n}_gpu.txt'):
        mem = max([int(l.split(',')[1].split()[0]) for l in open(f'{B}/live_{n}_gpu.txt') if l.count(',') >= 2] or [0])
    if w:
        rep['groups'][f'live_{n}'] = {'processes': n, 'episodes': len(E), 'success': sum(d['labels']['success'] for _, d in E),
                                      'wall_s': w[0], 'eps_per_h': round(len(E) * 3600 / w[0], 1), 'gpu2_mem_max_MiB': mem}
for n in (4, 6):
    t = f'{B}/split_{n}.txt'; w = wall(t)
    if not w:
        continue
    P = eps(f'{B}/split_{n}_phys'); R = eps(f'{B}/split_{n}_render')
    g = {'physics_processes': n, 'physics_episodes': len(P), 'physics_success': sum(d['labels']['success'] for _, d in P),
         'physics_wall_s': w[0], 'physics_eps_per_h': round(len(P) * 3600 / w[0], 1)}
    if len(w) > 1 and R:
        g.update({'renders': len(R), 'render_wall_s': w[1], 'renders_per_h_gpu2': round(len(R) * 3600 / w[1], 1)})
    rep['groups'][f'split_{n}'] = g


def md5s(d):
    return [hashlib.md5(open(f, 'rb').read()).hexdigest() for f in sorted(glob.glob(d + '/wrist/*.jpg'))]


ref = md5s(f'{B}/live_1_p0/seg_train_s000500')
for n in (2, 3):
    o = md5s(f'{B}/live_{n}_p0/seg_train_s000500')
    if ref and o:
        rep['groups'].setdefault(f'live_{n}', {})['seed500_wrist_jpeg_md5_equal_to_N1'] = f'{sum(x == y for x, y in zip(ref, o))}/{max(len(ref), len(o))}'
for d, m in eps(f'{B}/live_*_p*'):
    S = m['labels']['sim']; r = S['rand']; lk = r['look']
    rep['episodes'].append({
        'episode': os.path.relpath(d, B), 'success': m['labels']['success'], 'reasons': S['reject_reasons'], 'failed_step': m['labels']['failed_step'],
        'frames': m['frames'], 'kept': S['train']['kept'], 'idle_share': S['train']['idle_share_kept'], 'push_N': S['push_force_peak_N'],
        'depth_mm': S['depth_mm'], 'turn_deg': S['turn_deg'], 'start_true': S['start_true'], 'dock': r['phys']['dock'], 'inhand': r['phys']['inhand'],
        'light': {'ev': lk['light']['exposure_ev'], 'dome': lk['light']['dome'], 'key': lk['light']['key'], 'n_extra': len(lk['light']['extra'])},
        'materials': {k: v['tex'] for k, v in lk['materials'].items()}, 'cap_hue_deg': lk['cap']['head_hue_deg'],
        'tags': {k: (v if isinstance(v, bool) else v['mode'] + (f" id{v['id']} x{v['scale']}" if v['mode'] == 'random' else '')) for k, v in lk['tags'].items()},
        'camera': lk['camera'], 'clutter': [c['zone'] for c in lk['clutter']], 'wall_s': S['wall_s']})
json.dump(rep, open(f'{B}/report.json', 'w'), indent=1)
print('| group | eps | success | wall s | eps/h | notes |\n|---|---|---|---|---|---|')
for k, g in rep['groups'].items():
    print(f"| {k} | {g.get('episodes', g.get('physics_episodes'))} | {g.get('success', g.get('physics_success'))} | "
          f"{g.get('wall_s', g.get('physics_wall_s'))} | {g.get('eps_per_h', g.get('physics_eps_per_h'))} | "
          f"{ {kk: v for kk, v in g.items() if kk in ('gpu2_mem_max_MiB', 'seed500_wrist_jpeg_md5_equal_to_N1', 'renders', 'render_wall_s', 'renders_per_h_gpu2')} } |")
for e in rep['episodes']:
    print(json.dumps(e))
