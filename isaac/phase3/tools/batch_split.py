"""Trajectory split of the batch (REVIEW_phase3 section 4): val = seed % 10 == 0, train = the rest; seeds >= 900000
(held-out eval starts) never go to train or val; stage C (nominal, G2) is its own dataset. Successes only.
    python tools/batch_split.py out/v0_real/batch   -> out/v0_real/batch/split.json"""
import glob, json, os, sys  # noqa: E401

B = sys.argv[1]; out = {}
for st in sorted(os.listdir(B)):
    d = os.path.join(B, st)
    if not os.path.isdir(d) or st == 'logs':
        continue
    rows = {'train': [], 'val': [], 'eval_only': [], 'rejected': []}
    for m in sorted(glob.glob(os.path.join(d, '*', 'meta.json'))):
        meta = json.load(open(m)); seed = int(meta['labels']['sim']['seed']); ep = os.path.basename(os.path.dirname(m))
        if not meta['labels'].get('success'):
            rows['rejected'].append(ep)
        elif seed >= 900000:
            rows['eval_only'].append(ep)
        else:
            rows['val' if seed % 10 == 0 else 'train'].append(ep)
    out[st] = {k: v for k, v in rows.items()}
    out[st]['counts'] = {k: len(v) for k, v in rows.items()}
json.dump(out, open(os.path.join(B, 'split.json'), 'w'), indent=1)
print(json.dumps({k: v['counts'] for k, v in out.items()}))
