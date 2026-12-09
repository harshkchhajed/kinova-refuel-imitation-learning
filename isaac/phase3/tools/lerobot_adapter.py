#!/usr/bin/env python3
"""Run the UNCHANGED converter kinova_refuel_sim/tools/to_lerobot.py on ep_record episodes that have no sim world
(real_team_001, Isaac phase 2). The converter calls port_goal(labels.world) for every variant and computes
'split' from world >= 100; neither exists for these episodes. This adapter stages each episode in a temp folder
(symlinks to data.npz / wrist / ext, meta.json copy with labels.world = -1) and replaces port_goal by a zero goal
(the 'baseline' and 'wrist' variants never use it). Third gap (found 12-08 on real_team_001 itself): the converter
reads labels.steps as the sim agent's [name, ok, {dict}], while ep_record (real and phase 2) writes
[name, ok, seconds, text]; the staged meta turns each step into [name, ok, {'seconds', 'text'}].
Run in the ACT / LeRobot venv ($ACT_VENV):

    $ACT_VENV/bin/python tools/lerobot_adapter.py --episodes EP_DIR [EP_DIR ...] --skill insert_lock \\
        --root /tmp/.../lerobot_sim [--variant baseline]"""
import argparse
import json
import os
import sys
import tempfile

CONV = os.environ.get('KINOVA_REFUEL_SIM_TOOLS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'gazebo', 'tools'))

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', nargs='+', required=True)
ap.add_argument('--skill', default='insert_lock')
ap.add_argument('--root', required=True)
ap.add_argument('--variant', default='baseline')
a = ap.parse_args()

stage = tempfile.mkdtemp(prefix='p2_lerobot_stage_', dir=os.path.dirname(os.path.abspath(a.root)))
for ep in a.episodes:
    ep = os.path.abspath(ep); d = os.path.join(stage, os.path.basename(ep)); os.makedirs(d)
    for f in ('data.npz', 'wrist', 'ext'):
        if os.path.exists(os.path.join(ep, f)):
            os.symlink(os.path.join(ep, f), os.path.join(d, f))
    m = json.load(open(os.path.join(ep, 'meta.json')))
    m['labels']['world'] = -1
    m['labels']['steps'] = [[st[0], st[1], {'seconds': st[2], 'text': st[3]}] if len(st) == 4 and not isinstance(st[2], dict)
                            else st for st in m['labels'].get('steps', [])]
    json.dump(m, open(os.path.join(d, 'meta.json'), 'w'))
sys.path.insert(0, CONV)
import to_lerobot  # noqa: E402

to_lerobot.port_goal = lambda world, rng: (0.0, 0.0, 0.0, 0.0)
sys.argv = ['to_lerobot.py', '--src', stage, '--skill', a.skill, '--root', a.root, '--variant', a.variant]
to_lerobot.main()
print('staged in', stage)
