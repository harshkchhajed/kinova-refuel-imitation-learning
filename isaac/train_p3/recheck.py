#!/usr/bin/env python3
"""The 7 dataset re-checks of REVIEW_dataset_train_plan.md section 1, on the finished phase 3 segment datasets.
Read-only. Run on the server in the training env (LeRobot 0.4.4), nice 19:

    nice -n 19 taskset -c 1-15,17-31 $ACT_VENV/bin/python recheck.py [--out recheck.json]

1 info.json counts; 2 sources.json (no skipped, removed 2.3-5.4 %, gripper cmd_grip); 3 parquet state / action vs
seg_convert.episode_view, every episode, max diff < 1e-6; 4 video frames = total_frames, 6 frames in 10 random
episodes within 5 grey levels of the JPEG; 5 stats.json (joint std 0.11-0.28 rad, gripper mean 0.89 / std 0.31,
no std < 0.05); 6 one batch through LeRobotDataset with a 50-step action window (action_is_pad at episode ends, no
timestamp error), also with an episode subset; 7 no val seed in train (seed % 10 == 0 only in val, none >= 900000)."""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.environ.get('P3_DS', os.environ.get('DATASET_DIR', 'DATASET_DIR_not_set'))
P3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'phase3')
EXPECT = {'train': (347, 146871), 'val': (39, 17150), 'nominal': (49, 20756)}
FPS, CHUNK = 10, 50


def seed_of(src):
    b = os.path.basename(src.rstrip('/'))
    return int(b.split('_s')[1].split('_')[0])


def sources(split):
    with open(os.path.join(ROOT, split, 'sources.json')) as f:
        return json.load(f)


def frames_table(split):
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(ROOT, split, 'data', 'chunk-*', 'file-*.parquet')))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return df.sort_values('index').reset_index(drop=True)


def c1_info():
    out = {}
    for s, (ne, nf) in EXPECT.items():
        with open(os.path.join(ROOT, s, 'meta', 'info.json')) as f:
            i = json.load(f)
        out[s] = {'episodes': i['total_episodes'], 'frames': i['total_frames'],
                  'ok': i['total_episodes'] == ne and i['total_frames'] == nf}
    return all(v['ok'] for v in out.values()), out


def c2_sources():
    out = {}
    for s in EXPECT:
        src = sources(s)
        rp = [x['removed_pct'] for x in src if 'removed_pct' in x]
        out[s] = {'n': len(src), 'skipped': sum('skipped' in x for x in src),
                  'removed_pct_min': min(rp), 'removed_pct_max': max(rp),
                  'removed_pct_total': round(100.0 * sum(x['removed'] for x in src) / sum(x['frames'] for x in src), 2),
                  'gripper_not_cmd': sum(x.get('gripper_action') != 'cmd_grip' for x in src),
                  'not_success': sum(not x.get('success') for x in src)}
        o = out[s]
        o['ok'] = (o['skipped'] == 0 and o['gripper_not_cmd'] == 0 and o['not_success'] == 0
                   and 2.3 <= o['removed_pct_min'] and o['removed_pct_max'] <= 5.4)
    return all(v['ok'] for v in out.values()), out


def c3_parquet():
    sys.path.insert(0, P3)
    import seg_convert
    out = {}
    for s in EXPECT:
        df = frames_table(s); src = sources(s)
        st = np.stack(df['observation.state'].to_numpy()); ac = np.stack(df['action'].to_numpy())
        ep = df['episode_index'].to_numpy(); fi = df['frame_index'].to_numpy()
        worst, bad = 0.0, []
        for e, x in enumerate(src):
            v = seg_convert.episode_view(x['source'], 3, True, 'wrist')
            m = ep == e
            if m.sum() != len(v['idx']) or not np.array_equal(fi[m], np.arange(m.sum())):
                bad.append([e, 'length/frame_index']); continue
            d = max(np.abs(st[m] - v['state']).max(), np.abs(ac[m] - v['action']).max())
            worst = max(worst, float(d))
            if d >= 1e-6:
                bad.append([e, float(d)])
        out[s] = {'episodes': len(src), 'max_diff': worst, 'bad': bad[:10], 'ok': not bad}
    return all(v['ok'] for v in out.values()), out


def video_frame_count(split):
    import av
    n = 0
    for f in sorted(glob.glob(os.path.join(ROOT, split, 'videos', 'observation.images.wrist', 'chunk-*', 'file-*.mp4'))):
        with av.open(f) as c:
            n += sum(1 for _ in c.decode(video=0))
    return n


def c4_video(rng):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    sys.path.insert(0, P3)
    import seg_convert
    out = {}
    for s in EXPECT:
        n = video_frame_count(s)
        with open(os.path.join(ROOT, s, 'meta', 'info.json')) as f:
            tot = json.load(f)['total_frames']
        ds = LeRobotDataset('local/kinova_segment', root=os.path.join(ROOT, s))
        src = sources(s); diffs = []
        for e in sorted(rng.choice(len(src), size=min(10, len(src)), replace=False)):
            v = seg_convert.episode_view(src[e]['source'], 3, True, 'wrist')     # kept frames, as the converter
            start = int(ds.meta.episodes[int(e)]['dataset_from_index'])
            for j in sorted(rng.choice(len(v['idx']), size=6, replace=False)):
                img = ds[start + int(j)]['observation.images.wrist']           # float CHW RGB in [0, 1]
                dec = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                jpg = cv2.imread(os.path.join(src[e]['source'], 'wrist', f'{int(v["idx"][j]):06d}.jpg'))[:, :, ::-1]
                g1 = cv2.cvtColor(dec, cv2.COLOR_RGB2GRAY).astype(np.float32)
                g2 = cv2.cvtColor(np.ascontiguousarray(jpg), cv2.COLOR_RGB2GRAY).astype(np.float32)
                diffs.append([int(e), int(j), round(float(np.abs(g1 - g2).mean()), 2)])
        mx = max(d[2] for d in diffs)
        out[s] = {'video_frames': n, 'total_frames': tot, 'grey_diff_max': mx,
                  'grey_diff_median': float(np.median([d[2] for d in diffs])), 'samples': len(diffs),
                  'ok': n == tot and mx < 5.0}
    return all(v['ok'] for v in out.values()), out


def c5_stats():
    out = {}
    for s in EXPECT:
        with open(os.path.join(ROOT, s, 'meta', 'stats.json')) as f:
            st = json.load(f)
        o = {}
        for k in ('observation.state', 'action'):
            sd = np.asarray(st[k]['std'], float); mu = np.asarray(st[k]['mean'], float)
            o[k] = {'joint_std': [round(x, 3) for x in sd[:6]], 'grip_mean': round(mu[6], 3), 'grip_std': round(sd[6], 3),
                    'min_std': round(float(sd.min()), 3)}
            o[k]['ok'] = bool((sd[:6] >= 0.11).all() and (sd[:6] <= 0.28).all() and sd.min() >= 0.05
                              and abs(mu[6] - 0.89) <= 0.03 and abs(sd[6] - 0.31) <= 0.03)
        im = st.get('observation.images.wrist', {})
        o['image_std_min'] = round(float(np.min(im['std'])), 3) if 'std' in im else None
        o['ok'] = o['observation.state']['ok'] and o['action']['ok']
        out[s] = o
    # the training runs normalize with these: train (M, S) and nominal (N)
    return out['train']['ok'] and out['nominal']['ok'], out


def c6_window(subsets):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dt = {'action': [i / FPS for i in range(CHUNK)]}
    out = {}
    for name, split, eps in [('train', 'train', None)] + subsets:
        ds = LeRobotDataset('local/kinova_segment', root=os.path.join(ROOT, split), episodes=eps, delta_timestamps=dt)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, num_workers=0,   # 0: check 4 decoded in this process (forked decoders fail)
                                         generator=torch.Generator().manual_seed(1000))
        b = next(iter(dl))
        epi = ds.meta.episodes
        use = eps if eps is not None else list(range(ds.meta.total_episodes))
        e0 = int(use[0]); last = int(epi[e0]['dataset_to_index']) - 1
        if eps is not None:            # index inside the subset dataset
            last = int(epi[e0]['length']) - 1
        x = ds[last]; pad = x['action_is_pad']
        ok_end = bool(pad[0].item() is False and pad[1:].all().item())
        x2 = ds[last - 10]; ok_mid = int(x2['action_is_pad'].sum()) == CHUNK - 11
        x3 = ds[0]; ok_start = not bool(x3['action_is_pad'].any())
        ok_shape = tuple(b['action'].shape) == (64, CHUNK, 7) and tuple(b['observation.images.wrist'].shape) == (64, 3, 240, 320)
        same = bool(torch.allclose(x['action'][0], x['action'][1:][~pad[1:]], atol=0) if (~pad[1:]).any() else True)
        out[name] = {'len': len(ds), 'num_episodes': ds.num_episodes, 'batch_action': list(b['action'].shape),
                     'batch_image': list(b['observation.images.wrist'].shape),
                     'pads_in_batch': int(b['action_is_pad'].sum()), 'end_pad_ok': ok_end,
                     'pad_10_before_end_ok': bool(ok_mid), 'start_no_pad': ok_start, 'shape_ok': ok_shape,
                     'pad_copies_last': same,
                     'ok': ok_end and bool(ok_mid) and ok_start and ok_shape}
    return all(v['ok'] for v in out.values()), out


def c7_split():
    seeds = {s: [seed_of(x['source']) for x in sources(s)] for s in EXPECT}
    tr, va, no = (set(seeds[k]) for k in ('train', 'val', 'nominal'))
    out = {'train_seeds_mod10_0': sorted(x for x in tr if x % 10 == 0), 'val_seeds_not_mod10_0': sorted(x for x in va if x % 10),
           'train_val_overlap': sorted(tr & va), 'train_ge_900000': sorted(x for x in tr if x >= 900000),
           'train_range': [min(tr), max(tr)], 'val_range': [min(va), max(va)], 'nominal_range': [min(no), max(no)],
           'nominal_val_seeds': sorted(x for x in no if x % 10 == 0), 'train_nominal_overlap': sorted(tr & no)}
    ok = not (out['train_seeds_mod10_0'] or out['val_seeds_not_mod10_0'] or out['train_val_overlap']
              or out['train_ge_900000'] or out['train_nominal_overlap'])
    return ok, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='recheck.json')
    ap.add_argument('--only', nargs='*', type=int)
    a = ap.parse_args()
    rng = np.random.default_rng(1000)
    with open(os.environ.get('P3_EPISODES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'episodes.json'))) as f:
        sub = json.load(f)
    subsets = [('N_subset', 'nominal', sub['N']), ('S_subset', 'train', sub['S'])]
    checks = [(1, 'info', c1_info), (2, 'sources', c2_sources), (3, 'parquet_vs_view', c3_parquet),
              (4, 'video', lambda: c4_video(rng)), (5, 'stats', c5_stats), (6, 'window', lambda: c6_window(subsets)),
              (7, 'split', c7_split)]
    res = {}
    for i, name, fn in checks:
        if a.only and i not in a.only:
            continue
        ok, det = fn()
        res[f'{i}_{name}'] = {'pass': bool(ok), 'detail': det}
        print(f'[recheck] {i} {name}: {"PASS" if ok else "FAIL"} {json.dumps(det)[:900]}', flush=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    ok = all(v['pass'] for v in res.values())
    print('[recheck] all pass' if ok else '[recheck] SOME FAILED', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
