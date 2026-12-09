#!/usr/bin/env python3
"""repair_labels.py DIR [DIR..]: episodes saved without their labels (meta.json success None: the recorder 'stop' was
lost and the episode was closed by the next 'start') get the labels the engine wrote, from .NAME_labels.json or, else,
from engine_log.jsonl in the same folder (12-06, independent review)."""
import glob
import json
import os
import sys

fixed = left = 0
for root in sys.argv[1:]:
    root = os.path.expanduser(root)
    log = {}
    lp = os.path.join(root, 'engine_log.jsonl')
    if os.path.exists(lp):
        for line in open(lp):
            d = json.loads(line)
            if 'truth' in d:
                log[d['episode']] = {k: v for k, v in d.items() if k not in ('episode', 'time')}
    for mf in glob.glob(os.path.join(root, '*', 'meta.json')):
        m = json.load(open(mf))
        if m['labels'].get('success') is not None and 'world' in m['labels']:
            continue
        name = m['name']
        lab = None
        lf = os.path.join(root, f'.{name}_labels.json')
        if os.path.exists(lf):
            lab = json.load(open(lf))
        elif name in log:
            lab = log[name]
        if lab is None:
            left += 1
            continue
        lab['recording'] = 'labels repaired (recorder stop lost)'
        m['labels'] = lab
        json.dump(m, open(mf, 'w'), indent=1)
        fixed += 1
print(f'repaired {fixed}, still unlabeled {left}')
