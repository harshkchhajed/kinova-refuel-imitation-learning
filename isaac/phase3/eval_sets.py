"""Held-out evaluation sets (review G3), as seeds + modes for segment.py (the start states; a policy is later run
from the same starts). Seeds 900000+ are never used for training (training seeds < 900000).

    python3 eval_sets.py [--n 20]      -> eval_sets.json and the segment.py command line per set
Sets: nominal (nominal look and dock, sampled start error and in-hand pose), notag (nominal + every tag removed),
heldout_look (randomized look from the held-out textures 20-23 only), shifted (nominal + an extra 3 mm lateral start
shift in a random direction, on top of the sampled start error; randomize.SHIFT_MM)."""
import argparse
import json
import os

SETS = {'nominal': 900000, 'notag': 901000, 'heldout_look': 902000, 'shifted': 903000}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); a = ap.parse_args()
    out = {k: {'mode': k, 'seeds': list(range(s, s + a.n))} for k, s in SETS.items()}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_sets.json'), 'w'), indent=1)
    for k, v in out.items():
        print(f'GPU=2 ./run3.sh segment.py --render 1 --mode {v["mode"]} --prefix eval --out out/v0_real/eval_{k} '
              f'--seeds {" ".join(map(str, v["seeds"]))}')
