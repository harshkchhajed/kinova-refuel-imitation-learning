#!/usr/bin/env python3
"""Episode subsets for runs N and S (REVIEW_dataset_train_plan.md section 2), from the datasets' sources.json and
each source episode's meta.json. Writes episodes.json next to this file:
  N: nominal episodes without the 5 val seeds (seed % 10 == 0) -> 44 expected;
  S: train episodes with the expert deadband (labels.sim.rand.phys.expert.deadband_mm) under 2.3 mm -> 163 expected.

    $ACT_VENV/bin/python episodes.py"""
import json
import os

ROOT = os.environ.get('P3_DS', os.environ.get('DATASET_DIR', 'DATASET_DIR_not_set'))
HERE = os.path.dirname(os.path.abspath(__file__))
DEADBAND_MAX_MM = 2.3


def seed_of(src):
    return int(os.path.basename(src.rstrip('/')).split('_s')[1].split('_')[0])


def load(split):
    with open(os.path.join(ROOT, split, 'sources.json')) as f:
        return [x for x in json.load(f) if 'skipped' not in x]


def deadband(src):
    with open(os.path.join(src, 'meta.json')) as f:
        return float(json.load(f)['labels']['sim']['rand']['phys']['expert']['deadband_mm'])


def main():
    nom, tr = load('nominal'), load('train')
    n = [i for i, x in enumerate(nom) if seed_of(x['source']) % 10 != 0]
    db = [deadband(x['source']) for x in tr]
    s = [i for i, d in enumerate(db) if d < DEADBAND_MAX_MM]
    out = {'N': n, 'S': s,
           'N_seeds_held_out': [seed_of(x['source']) for x in nom if seed_of(x['source']) % 10 == 0],
           'S_rule': f'train deadband_mm < {DEADBAND_MAX_MM}',
           'S_frames': sum(tr[i]['kept'] for i in s), 'N_frames': sum(nom[i]['kept'] for i in n),
           'train_deadband_over_2p3_pct': round(100.0 * sum(d >= DEADBAND_MAX_MM for d in db) / len(db), 1)}
    with open(os.environ.get('P3_EPISODES', os.path.join(HERE, 'episodes.json')), 'w') as f:
        json.dump(out, f, indent=1)
    print(f'N {len(n)} episodes ({out["N_frames"]} frames, held out {out["N_seeds_held_out"]}); '
          f'S {len(s)} episodes ({out["S_frames"]} frames); train deadband >= 2.3 mm: {out["train_deadband_over_2p3_pct"]} %')


if __name__ == '__main__':
    main()
