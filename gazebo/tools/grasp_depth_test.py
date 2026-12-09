#!/usr/bin/env python3
"""Pick reliability vs grasp depth (finger pad coverage of the cap head), same cap pose, ground-truth scored (12-06).
    python3 tools/grasp_depth_test.py --world real_1 --pose 0.1183 -0.2661 2.11 --depths -0.001 0.004 0.009 --trials 3"""
import argparse
import json
import os

from batch import SIM, ra, sh
from batch_real import truth_full
from data_engine import clear_held, reset_caps

ap = argparse.ArgumentParser()
ap.add_argument('--world', default='real_1')
ap.add_argument('--pose', type=float, nargs=3, required=True)
ap.add_argument('--depths', type=float, nargs='+', required=True)
ap.add_argument('--trials', type=int, default=3)
a = ap.parse_args()
gt = json.load(open(f'{SIM}/runs/worlds/{a.world}.json'))
os.environ['RA_PARTS'] = 'real'
for d in a.depths:
    os.environ['RA_HOLD_DEPTH'] = str(d)
    ok = 0
    for k in range(a.trials):
        ra('grip', 'open')
        clear_held()
        ra('stow')
        reset_caps(gt, tuple(a.pose))
        ra('scan')
        r = ra('pick', 1)
        p, R = truth_full()['cap_1']
        held = r['ok'] and p[2] > 0.05                   # lifted off the table (world z of the plug tip)
        ok += held
        print(json.dumps({'depth': d, 'coverage_pct': round((d + 0.029) / 0.043 * 100), 'trial': k, 'verdict': r['verdict'],
                          'finger': r['evidence'].get('finger'), 'tip_z': round(float(p[2]), 3), 'held': bool(held)}), flush=True)
    print(json.dumps({'depth': d, 'held': ok, 'of': a.trials}), flush=True)
ra('grip', 'open')
