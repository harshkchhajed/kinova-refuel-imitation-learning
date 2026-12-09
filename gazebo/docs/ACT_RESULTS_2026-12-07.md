# ACT closed-loop test in the Gazebo sim (2026-12-07)

Copied from the night-run summary; numbers unchanged.

Dataset v2_all: 189 successful episodes, 91009 frames (idle-trimmed from 126081), 33 scenes, re-grasp in 90 episodes.
Recorded by the data engine (`tools/data_engine.py`) with the scripted expert; converted with `tools/to_lerobot.py`.

Training: last logged 69K steps, loss 0.046; checkpoints 020000, 040000, 060000, last.

Scripted expert (training scenes): 195/264 = 74 % success.

ACT closed-loop test (held-out scenes 101-102, checkpoint 'last', `tools/act_eval.py` + `tools/act_server.py`):
6 episodes run by ACT, 0 locked at the end, 0 locked at any point; 2 scripted picks failed (not counted).

| world | ep | tip mm | off axis mm | lug deg | reached port | > 50 mm | steps | ms / inference |
|---|---|---|---|---|---|---|---|---|
| 101 | 0 | -10.8 | 25.8 | -0.0 | no | no | 893 | 1.9 |
| 101 | 1 | -37.4 | 139.1 | 2.3 | no | no | 893 | 1.9 |
| 101 | 2 | -34.1 | 138.7 | 0.6 | no | no | 894 | 1.8 |
| 101 | 3 | -41.3 | 143.1 | 3.1 | no | no | 892 | 1.9 |
| 102 | 0 | -49.8 | 140.6 | 0.9 | no | no | 892 | 1.9 |
| 102 | 2 | -56.1 | 143.3 | 1.2 | yes | no | 893 | 1.9 |

Diagnosis: the policy stalled at the expert's pause points, where idle frames have action equal to state, with
re-planning every 20 steps. A control run that executed full 100-action chunks (3 episodes with a held cap) brought
one cap into the port (57.6 mm deep, 2.4 mm off axis), still not locked. This led to the hybrid split used in Isaac
phase 3: scripted approach, learned insert and lock.
