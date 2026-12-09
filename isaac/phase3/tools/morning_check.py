"""Morning checklist of the phase 3 batch (REVIEW_phase3.md section 4), read-only on the data, no Isaac:

    python tools/morning_check.py out/v0_real/batch [--sheet 40]   -> batch/morning_report.json, batch/contact_sheet.jpg
1 counts per stage (attempted, passed, rejected by reason), chunk exit codes, lag 0 in every render chunk log;
2 gate stats per physics stage (contact share among passes, force max, idle max);
3 frame 0 per render (neighbour differences over frames 0-3 <= 3x the episode median), arm-check summary, render chunks
  that overlapped a foreign GPU 2 process (gpu2_apps.log vs render_chunks.txt);
4 every render: qpos identical to its source, 2 JPEGs per frame;
5 contact sheet: N random renders x (wrist, ext) at 3 frames (start, mid-insert, after the lock)."""
import argparse, collections, datetime, glob, json, os, random, re  # noqa: E401

import cv2
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('batch'); ap.add_argument('--sheet', type=int, default=40); a = ap.parse_args()
B = a.batch; rep = {}


def small(p):
    return cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)


# 1 + 2: physics stages
for st in ['A', 'B_nominal', 'B_notag', 'B_heldout_look', 'B_shifted', 'C']:
    rows = [json.load(open(m)) for m in sorted(glob.glob(f'{B}/{st}/*/meta.json'))]
    if not rows:
        continue
    reasons = collections.Counter()
    for r in rows:
        if not r['labels']['success']:
            S = r['labels']['sim']
            for x in (S.get('reject_reasons') or [f"failed at {r['labels'].get('failed_step')}"]):
                reasons[re.sub(r'[\d.]+', '#', x)[:80]] += 1
    ok = [r for r in rows if r['labels']['success']]
    fmax = [max([max(v['axial_abs'], v['lateral']) for v in (r['labels']['sim'].get('force_peaks_per_step_N') or {}).values()] or [0]) for r in ok]
    rep[st] = {'attempted': len(rows), 'passed': len(ok), 'pass_rate': round(len(ok) / len(rows), 3), 'rejected_by_reason': dict(reasons),
               'contact_share_of_passes': round(np.mean([((r['labels']['sim'].get('wall_contact') or {}).get('ticks', 0) > 0) for r in ok]), 3) if ok else None,
               'force_max_N': round(max(fmax), 2) if fmax else None, 'idle_max': max(r['labels']['sim']['train']['idle_share_kept'] for r in ok) if ok else None,
               'frames_median': int(np.median([r['frames'] for r in ok])) if ok else None,
               'turn_after_release_min': min((r['labels']['sim'].get('post_release') or {}).get('turn_after_release_deg', 99) for r in ok) if ok else None}
# chunk exit codes
drv = open(f'{B}/driver.log').read().splitlines()
codes = collections.Counter(re.search(r'exit (\d+)', l).group(1) for l in drv if re.search(r'chunk \S+ exit \d+', l))
rep['chunks'] = {'exit_codes': dict(codes), 'stopped': os.path.exists(f'{B}/STOPPED')}
lag = {}
for L in sorted(glob.glob(f'{B}/logs/[DE]_*.log')):
    m = re.findall(r'\[lagtest\].*-> lag (\S+);', open(L, errors='ignore').read()); lag[os.path.basename(L)] = m
rep['render_chunk_lag'] = {'chunks': len(lag), 'all_lag_0': all(v == ['0'] for v in lag.values()),
                           'not_ok': {k: v for k, v in lag.items() if v != ['0']}}
# 3: renders
chunks = [l.split() for l in open(f'{B}/render_chunks.txt')]          # label, start date time, end date time
foreign = []
for l in open(f'{B}/gpu2_apps.log'):
    if ' pid ' in l and 'render_replay.py' not in l:
        foreign.append(datetime.datetime.strptime(l[:19], '%Y-%m-%d %H:%M:%S'))
overlap = []
for c in chunks:
    t0 = datetime.datetime.strptime(c[1] + ' ' + c[2], '%Y-%m-%d %H:%M:%S'); t1 = datetime.datetime.strptime(c[3] + ' ' + c[4], '%Y-%m-%d %H:%M:%S')
    n = sum(t0 <= t <= t1 for t in foreign)
    if n:
        overlap.append({'chunk': c[0], 'foreign_samples': n})
rep['gpu2'] = {'foreign_process_samples': len(foreign), 'render_chunks_overlapping_foreign': overlap}
renders = sorted(glob.glob(f'{B}/[DE]/*_L0')); suspects = sorted(glob.glob(f'{B}/[DE]/*.suspect'))
f0_bad, q_bad, jpg_bad, arm = [], [], [], []
for r in renders:
    m = json.load(open(f'{r}/meta.json')); src = m['labels']['sim']['render']['source']; ck = m['labels']['sim']['render'].get('checks') or {}
    arm.append(min(ck.get('arm_pre', 0), ck.get('arm_post', 0)))
    z = np.load(f'{r}/data.npz'); zs = np.load(f'{src}/data.npz')
    if not np.array_equal(z['qpos'], zs['qpos']):
        q_bad.append(r)
    nw, ne = len(glob.glob(f'{r}/wrist/*.jpg')), len(glob.glob(f'{r}/ext/*.jpg'))
    if not (nw == ne == len(z['qpos'])):
        jpg_bad.append((r, nw, ne, len(z['qpos'])))
    w = sorted(glob.glob(f'{r}/wrist/*.jpg')); im = [small(w[k]) for k in range(0, min(len(w), 60))]
    nd = np.array([np.abs(im[i + 1] - im[i]).mean() for i in range(len(im) - 1)]); med = float(np.median(nd))
    if any(x > 3 * med for x in nd[:3]):
        f0_bad.append({'render': os.path.basename(r), 'nd_0_3': [round(float(x), 2) for x in nd[:3]], 'median_first60': round(med, 3)})
rep['renders'] = {'count': len(renders), 'suspect': len(suspects), 'frame0_fail': f0_bad, 'qpos_mismatch': q_bad, 'jpeg_count_mismatch': jpg_bad,
                  'arm_check_min': round(min(arm), 3) if arm else None, 'arm_check_p5': round(float(np.percentile(arm, 5)), 3) if arm else None}
# 5: contact sheet
random.seed(0); pick = random.sample(renders, min(a.sheet, len(renders))); tiles = []
for r in pick:
    m = json.load(open(f'{r}/meta.json')); n = m['frames']; steps = m['labels']['steps']
    ins = int(round(steps[0][2] * 10 * 0.7)); lk = min(n - 1, int(round((steps[0][2] + steps[1][2]) * 10)) + 2)
    row = []
    for k in (0, ins, lk):
        for cam in ('wrist', 'ext'):
            im = cv2.resize(cv2.imread(f'{r}/{cam}/{k:06d}.jpg'), (160, 120))
            cv2.putText(im, f'{os.path.basename(r)[10:17]} {cam[0]}{k}', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            row.append(im)
    tiles.append(np.hstack(row))
sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
cv2.imwrite(f'{B}/contact_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
rep['contact_sheet'] = {'renders': [os.path.basename(p) for p in pick], 'file': f'{B}/contact_sheet.jpg', 'layout': '2 renders per row; per render wrist|ext at frame 0, 70 % of the insert, 2 frames into the lock... (frames 0, mid-insert, lock)'}
json.dump(rep, open(f'{B}/morning_report.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'contact_sheet'}, indent=1)[:6000])
