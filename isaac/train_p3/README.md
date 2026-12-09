# ACT training on the phase 3 segment data (snapshot, training in progress)

Read-only snapshot of the training scripts at commit b288310 (2026-12-09). Training was still running when this
snapshot was taken, and no trained policy has been evaluated in closed loop yet, so there are no results here.

| file | what |
|---|---|
| `train_run.sh` | one ACT run with LeRobot (`lerobot-train`): M = full train split, N = nominal set, S = train episodes with a small expert deadband |
| `tfs.json` | image augmentation settings |
| `episodes.py` | picks the episode subsets for runs N and S |
| `recheck.py` | dataset re-checks before training |
| `g1b.py` | offline score of each checkpoint on held-out episodes (open loop, for ranking only) |
| `auto.sh` | the unattended pipeline: wait for the datasets, re-check, start M, N and S, run the scorer |

Environment: `ACT_VENV` (LeRobot 0.4.4 venv), `DATASET_DIR` (the converted segment datasets from
`../phase3/tools/to_lerobot_segment.py`, with `train/`, `val/` and `nominal/`), `TRAIN_DIR` (run outputs; defaults
to this folder in the Python scripts). The scripts pin GPU 1 and CPUs 1-15,17-31 of the machine they ran on.
