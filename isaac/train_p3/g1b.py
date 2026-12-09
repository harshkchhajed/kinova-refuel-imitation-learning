#!/usr/bin/env python3
"""G1b offline gate (REVIEW_dataset_train_plan.md sections 2-3): score ACT checkpoints on the 39 val episodes of the
phase 3 segment dataset, teacher-forced (true state + true wrist frame at every kept frame), no rendering.
Pick checkpoints by G1b, never by training loss.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 nice -n 19 taskset -c 1-15,17-31 \
        $ACT_VENV/bin/python g1b.py --runs M N S [--watch]      # score every checkpoint (new ones only)
    ... g1b.py --oracle                                                       # scoring check: true actions as the policy

Per checkpoint, at every val frame t the policy predicts a 50-step chunk P[t] (VAE latent 0, LeRobot's inference).
- L1 (deg, 6 arm joints) at chunk steps 1, 10, 25 against the true actions a[t+k-1], pooled over val frames.
  Gate: L1 at step 10 < 0.3 deg.
- Progress ratio on insert-phase frames: |P[t][24] - s[t]| / |a[t+24] - s[t]| (arm joints, L2). Frames with a true
  lead under 0.1 deg are left out (counted). Gate: median >= 0.8 and < 5 % of frames below 0.3 (the stall trap).
- Executed stream E (the runner's chunking: plan at frames 0, 25, 50, ..., execute 25 steps of each plan).
  Lock start: first frame (after the first insert frame) where |E[t].joint_6 - s[t].joint_6| > LOCK_LEAD_DEG; the
  same detector on the true actions gives the reference frame (its offset to the 'lock' phase label is logged).
  Gripper: first frame with E[t].gripper < 0.5 against the first true action 0. Gate: within 5 frames in 35 / 39
  episodes for each.
Ranking (best checkpoint per run): gates passed, then lock + gripper hits, then L1 at step 10.
Results: g1b/<run>_<step>.json per checkpoint and g1b/summary.json (table)."""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

H = os.environ.get('TRAIN_DIR', os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(os.environ.get('P3_DS', os.environ.get('DATASET_DIR', 'DATASET_DIR_not_set')), 'val')
P3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'phase3')
FINAL = {'M': 100000, 'N': 30000, 'S': 60000}
CHUNK, EXEC = 50, 25
LOCK_LEAD_DEG = 1.5
L1_GATE, PR_MED_GATE, PR_LOW, PR_LOW_FRAC, HIT_FRAMES, HIT_NEED = 0.3, 0.8, 0.3, 0.05, 5, 35
DEG = 180.0 / np.pi


# ---------------------------------------------------------------- data
def load_val(decode=True):
    """Per episode: state [T,7], action [T,7], phase name per kept frame; images uint8 [N,240,320,3] (dataset order)."""
    import pandas as pd
    sys.path.insert(0, P3)
    import seg_convert
    fs = sorted(glob.glob(os.path.join(VAL, 'data', 'chunk-*', 'file-*.parquet')))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).sort_values('index').reset_index(drop=True)
    st = np.stack(df['observation.state'].to_numpy()).astype(np.float64)
    ac = np.stack(df['action'].to_numpy()).astype(np.float64)
    epi = df['episode_index'].to_numpy()
    with open(os.path.join(VAL, 'sources.json')) as f:
        src = [x for x in json.load(f) if 'skipped' not in x]
    eps = []
    for e, x in enumerate(src):
        m = np.flatnonzero(epi == e)
        v = seg_convert.episode_view(x['source'], 3, True, 'wrist')
        z, _ = seg_convert.load(x['source'])
        names = list(z['phases']); ph = np.array([names[int(p)] for p in z['phase'][v['idx']]])
        assert len(m) == len(v['idx']) and np.abs(st[m] - v['state']).max() < 1e-6, f'episode {e} does not match its source'
        eps.append({'e': e, 'rows': m, 'state': st[m], 'action': ac[m], 'phase': ph,
                    'name': os.path.basename(x['source'].rstrip('/'))})
    imgs = decode_images(len(df)) if decode else None
    return eps, imgs


def decode_images(n):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset('local/isaac_p3_val', root=VAL)
    assert len(ds) == n
    out = np.empty((n, 240, 320, 3), np.uint8)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=8)
    i = 0
    for b in dl:
        x = (b['observation.images.wrist'].permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8).numpy()
        idx = b['index'].numpy(); assert (idx == np.arange(i, i + len(idx))).all()
        out[i:i + len(x)] = x; i += len(x)
    return out


# ---------------------------------------------------------------- inference
def predict_all(ckpt, eps, imgs, bs=256):
    """Chunks [N,50,7] in dataset row order, unnormalized (LeRobot pre / post processors of the checkpoint)."""
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    dev = torch.device('cuda')
    pol = ACTPolicy.from_pretrained(ckpt).to(dev).eval()
    pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt)
    assert pol.config.chunk_size == CHUNK and pol.config.temporal_ensemble_coeff is None
    st = np.concatenate([e['state'] for e in eps]); rows = np.concatenate([e['rows'] for e in eps])
    order = np.argsort(rows); st = st[order]
    out = np.empty((len(st), CHUNK, 7), np.float32)
    with torch.no_grad():
        for i in range(0, len(st), bs):
            img = torch.from_numpy(imgs[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            b = pre({'observation.state': torch.from_numpy(st[i:i + bs]).float(), 'observation.images.wrist': img})
            out[i:i + bs] = post(pol.predict_action_chunk(b)).cpu().numpy()
    del pol
    torch.cuda.empty_cache()
    return out


def oracle_chunks(eps, n):
    out = np.empty((n, CHUNK, 7), np.float32)
    for e in eps:
        a = e['action']; T = len(a)
        for t in range(T):
            k = np.minimum(np.arange(t, t + CHUNK), T - 1)
            out[e['rows'][t]] = a[k]
    return out


# ---------------------------------------------------------------- metrics (numpy only)
def first(mask, start=0):
    i = np.flatnonzero(mask[start:])
    return int(i[0]) + start if len(i) else None


def executed_stream(P):
    """P [T,50,7] -> E [T,7]: plan at 0, 25, 50, ..., execute steps 0-24 of each plan."""
    T = len(P); t = np.arange(T)
    return P[(t // EXEC) * EXEC, t % EXEC]


def lock_frame(cmd, state, t0):
    return first(np.abs(cmd[:, 5] - state[:, 5]) * DEG > LOCK_LEAD_DEG, t0)


def score_episode(P, ep):
    s, a, ph = ep['state'], ep['action'], ep['phase']; T = len(a)
    r = {'name': ep['name'], 'T': T}
    for k in (1, 10, 25):
        t = np.arange(T - k + 1)
        r[f'l1_{k}'] = np.abs(P[t, k - 1, :6] - a[t + k - 1, :6]).mean(1) * DEG      # per frame, deg
    ins = np.flatnonzero((ph == 'insert') & (np.arange(T) + 24 < T))
    num = np.linalg.norm(P[ins, 24, :6] - s[ins, :6], axis=1); den = np.linalg.norm(a[ins + 24, :6] - s[ins, :6], axis=1)
    ok = den * DEG >= 0.1
    r['pr'] = num[ok] / den[ok]; r['pr_excluded'] = int((~ok).sum())
    E = executed_stream(P); t0 = first(ph == 'insert') or 0
    r['lock_label'] = first(ph == 'lock')
    r['lock_true'] = lock_frame(a, s, t0); r['lock_pred'] = lock_frame(E, s, t0)
    r['grip_true'] = first(a[:, 6] < 0.5); r['grip_pred'] = first(E[:, 6] < 0.5)
    for k in ('lock', 'grip'):
        tt, pp = r[f'{k}_true'], r[f'{k}_pred']
        r[f'{k}_delta'] = None if (tt is None or pp is None) else pp - tt
        r[f'{k}_hit'] = r[f'{k}_delta'] is not None and abs(r[f'{k}_delta']) <= HIT_FRAMES
    return r


def score(chunks, eps):
    per = [score_episode(chunks[e['rows']], e) for e in eps]
    l1 = {k: np.concatenate([p[f'l1_{k}'] for p in per]) for k in (1, 10, 25)}
    pr = np.concatenate([p['pr'] for p in per])
    res = {'n_episodes': len(per), 'n_frames': int(sum(p['T'] for p in per)),
           'l1_deg': {str(k): round(float(v.mean()), 4) for k, v in l1.items()},
           'l1_deg_median': {str(k): round(float(np.median(v)), 4) for k, v in l1.items()},
           'pr_median': round(float(np.median(pr)), 3), 'pr_frac_below_0p3': round(float((pr < PR_LOW).mean()), 4),
           'pr_frames': int(len(pr)), 'pr_excluded': int(sum(p['pr_excluded'] for p in per)),
           'pr_p10_p90': [round(float(np.percentile(pr, q)), 3) for q in (10, 90)],
           'lock_hits': int(sum(p['lock_hit'] for p in per)), 'grip_hits': int(sum(p['grip_hit'] for p in per)),
           'lock_missed': int(sum(p['lock_pred'] is None for p in per)), 'grip_missed': int(sum(p['grip_pred'] is None for p in per)),
           'lock_true_minus_label': sorted({int(p['lock_true'] - p['lock_label']) for p in per
                                            if p['lock_true'] is not None and p['lock_label'] is not None})}
    for k in ('lock', 'grip'):
        d = [abs(p[f'{k}_delta']) for p in per if p[f'{k}_delta'] is not None]
        res[f'{k}_abs_delta_median'] = float(np.median(d)) if d else None
        res[f'{k}_abs_delta_max'] = int(max(d)) if d else None
    g = {'l1_10': res['l1_deg']['10'] < L1_GATE, 'progress': res['pr_median'] >= PR_MED_GATE and res['pr_frac_below_0p3'] < PR_LOW_FRAC,
         'lock': res['lock_hits'] >= HIT_NEED, 'grip': res['grip_hits'] >= HIT_NEED}
    res['gates'] = g; res['gates_passed'] = int(sum(g.values())); res['pass'] = all(g.values())
    res['episodes'] = [{k: (v if not isinstance(v, np.ndarray) else None) for k, v in p.items()
                        if k in ('name', 'T', 'lock_label', 'lock_true', 'lock_pred', 'lock_delta', 'grip_true',
                                 'grip_pred', 'grip_delta', 'pr_excluded')}
                       | {'pr_median': round(float(np.median(p['pr'])), 3) if len(p['pr']) else None,
                          'l1_10': round(float(p['l1_10'].mean()), 4)} for p in per]
    return res


def rank_key(r):
    return (r['gates_passed'], r['lock_hits'] + r['grip_hits'], -r['l1_deg']['10'])


# ---------------------------------------------------------------- driver
def checkpoints(run):
    out = []
    for d in sorted(glob.glob(os.path.join(H, 'runs', f'act_{run}', 'checkpoints', '[0-9]*'))):
        pm = os.path.join(d, 'pretrained_model')
        need = [os.path.join(pm, f) for f in ('model.safetensors', 'config.json', 'train_config.json',
                                              'policy_postprocessor.json', 'policy_preprocessor.json')]
        if all(os.path.exists(f) for f in need) and time.time() - max(os.path.getmtime(f) for f in need) > 60:
            out.append((int(os.path.basename(d)), pm))
    return out


def line(run, step, r):
    g = r['gates']
    return (f'{run} {step:>6}: L1 {r["l1_deg"]["1"]:.3f}/{r["l1_deg"]["10"]:.3f}/{r["l1_deg"]["25"]:.3f} deg '
            f'[{"ok" if g["l1_10"] else "X"}]  PR med {r["pr_median"]:.2f}, <0.3 {100 * r["pr_frac_below_0p3"]:.1f} % '
            f'[{"ok" if g["progress"] else "X"}]  lock {r["lock_hits"]}/{r["n_episodes"]} [{"ok" if g["lock"] else "X"}]  '
            f'grip {r["grip_hits"]}/{r["n_episodes"]} [{"ok" if g["grip"] else "X"}]  -> {"PASS" if r["pass"] else "fail"}')


def summarize(out_dir):
    rows = {}
    for f in sorted(glob.glob(os.path.join(out_dir, '*_*.json'))):
        b = os.path.basename(f)[:-5]
        if b == 'oracle' or '_' not in b or not b.split('_')[1].isdigit():
            continue
        with open(f) as fh:
            r = json.load(fh)
        rows.setdefault(b.split('_')[0], []).append((int(b.split('_')[1]), r))
    summ = {}
    for run, lst in rows.items():
        lst.sort()
        best = max(lst, key=lambda x: rank_key(x[1]))
        summ[run] = {'table': [line(run, s, r) for s, r in lst], 'best_step': best[0], 'best_pass': best[1]['pass'],
                     'scored': [s for s, _ in lst]}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    return summ


def write_best(run, out_dir, complete=True):
    """<run>_best.txt (atomic): line 1 'PASS|FAIL <pretrained_model dir>' for the best checkpoint by the G1b ranking.
    complete=False (the run ended without its final checkpoint): always FAIL."""
    s = summarize(out_dir).get(run)
    if not s:
        return
    with open(os.path.join(out_dir, f'{run}_{s["best_step"]:06d}.json')) as f:
        r = json.load(f)
    ok = r['pass'] and complete
    txt = (f'{"PASS" if ok else "FAIL"} {r["ckpt"]}\n'
           f'G1b best of run {run}: step {s["best_step"]}, scored {s["scored"]}'
           f'{"" if complete else ", RUN ENDED WITHOUT ITS FINAL CHECKPOINT"}\n{line(run, s["best_step"], r)}\n')
    dst = os.path.join(H, f'{run}_best.txt')
    with open(dst + '.tmp', 'w') as f:
        f.write(txt)
    os.replace(dst + '.tmp', dst)
    print(f'[g1b] {run}_best.txt: ' + txt.replace('\n', ' | '), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=['M', 'N', 'S'])
    ap.add_argument('--watch', action='store_true', help='poll every 120 s until every run has its final checkpoint scored')
    ap.add_argument('--oracle', action='store_true', help='true actions as the policy (all gates must pass)')
    ap.add_argument('--ckpt', help='score one pretrained_model dir (name it with --tag)')
    ap.add_argument('--tag', default='extra')
    ap.add_argument('--out', default=os.path.join(H, 'g1b'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    eps, imgs = load_val(decode=not a.oracle)
    n = sum(len(e['rows']) for e in eps)
    print(f'[g1b] {len(eps)} val episodes, {n} frames loaded in {time.time() - t0:.0f} s', flush=True)
    if a.oracle:
        r = score(oracle_chunks(eps, n), eps)
        with open(os.path.join(a.out, 'oracle.json'), 'w') as f:
            json.dump(r, f, indent=1)
        print('[g1b] ' + line('oracle', 0, r) + f'  lock true-label offsets {r["lock_true_minus_label"]}', flush=True)
        return
    if a.ckpt:
        r = score(predict_all(a.ckpt, eps, imgs), eps)
        with open(os.path.join(a.out, f'{a.tag}.json'), 'w') as f:
            json.dump(r, f, indent=1)
        print('[g1b] ' + line(a.tag, 0, r), flush=True)
        return
    t_start, idle = time.time(), 0
    while True:
        for run in a.runs:
            for step, pm in checkpoints(run):
                f = os.path.join(a.out, f'{run}_{step:06d}.json')
                if os.path.exists(f):
                    continue
                t1 = time.time(); r = score(predict_all(pm, eps, imgs), eps); r['ckpt'] = pm
                r['score_s'] = round(time.time() - t1, 1)
                with open(f + '.tmp', 'w') as fh:
                    json.dump(r, fh, indent=1)
                os.replace(f + '.tmp', f)
                print(f'[g1b] {time.strftime("%H:%M:%S")} ' + line(run, step, r) + f'  ({r["score_s"]} s)', flush=True)
                with open(os.path.join(H, 'g1b_results.jsonl'), 'a') as fh:
                    fh.write(json.dumps({k: v for k, v in r.items() if k != 'episodes'} | {'run': run, 'step': step,
                                                                                         'time': time.strftime('%F %T'),
                                                                                         'line': line(run, step, r)}) + '\n')
                if step == FINAL[run]:
                    write_best(run, a.out)
        summ = summarize(a.out)
        done = all(FINAL[r] in summ.get(r, {}).get('scored', []) for r in a.runs)
        alive = any(os.system(f'tmux has-session -t =kinova_train_{r} 2>/dev/null') == 0 for r in a.runs)
        idle = idle + 1 if not alive else 0      # two loops without a training session: the last checkpoint is scored
        if a.watch and not done and idle >= 3 and time.time() - t_start > 900:   # runs ended or crashed
            print(f'[g1b] no kinova_train_* session alive and nothing new to score; stopping (runs without a final '
                  f'checkpoint: {[r for r in a.runs if FINAL[r] not in summ.get(r, {}).get("scored", [])]})', flush=True)
            for r in a.runs:
                if r in summ and FINAL[r] not in summ[r]['scored']:
                    write_best(r, a.out, complete=False)
            done = True
        if not a.watch or done:
            for run, s in summ.items():
                print(f'[g1b] best {run}: step {s["best_step"]} ({"PASS" if s["best_pass"] else "no pass"})', flush=True)
            return
        time.sleep(120)


if __name__ == '__main__':
    main()
