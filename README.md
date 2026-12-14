# Kinova Gen3 Lite refuel task: imitation-learning work in Gazebo and Isaac Sim

A Kinova Gen3 Lite arm picks a fuel-line cap, pushes it into a lock on a dock and turns it 30 degrees to latch it (a
bayonet lock). This repository holds the simulation and imitation-learning side of that project: a Gazebo data
engine with ACT training and evaluation, then an Isaac Sim 6.2 replica of the real setup, a scripted expert, and
randomized demonstrations for a hybrid policy.

![Phase 3: randomized insert-and-lock segments in Isaac Sim (sim only)](docs/media/phase3_randomized_segments.gif)

## How the project went

I started from the vision-based pipeline of my friend Harsh Shah's course team (ArUco tags + position-based visual servoing) and found
its failure modes on the real robot:

- On the 12-07 real demos, the wrapper around the pipeline opened the gripper before every pick (a stale closed
  gripper had caused false picks), gated the grasp on the finger reading, and reset state between runs. The gate
  that ran then read the finger after the lift; the peak-reading version is in the Jazzy build only.
- Afterwards I designed a dock-moved check and a payload (false-pick) check that combines the gripper reading and
  the wrist image. Both are unit-tested in a ROS 2 Jazzy build and have NOT run on hardware.

That pipeline and this work on it live in the team's repository and are not part of this one.

Then I took the imitation-learning path:

1. A Gazebo data engine and ACT (`gazebo/`). ACT reached 0 locks in closed loop: it stalled at the expert's pause
   points (details below).
2. An Isaac Sim replica of the real setup (`isaac/phase1`), a scripted expert with a recorder in the real episode
   format (`isaac/phase2`), and randomized demonstrations for a hybrid policy: scripted approach plus a learned
   insert and lock (`isaac/phase3`), and ACT training on that data (`isaac/train_p3`). Training is in progress;
   no learned-policy result is claimed here.

There is no reinforcement learning in this repository.

## Status

| part | folder | status |
|---|---|---|
| Gazebo (Humble + Fortress) sim, data engine, LeRobot converters, ACT server and evaluation | `gazebo/` | done; ACT result is negative (0 of 6) |
| Isaac phase 1: scene that matches the real setup, 7 versions, checks | `isaac/phase1/` | done and reviewed |
| Isaac phase 2: scripted expert and recorder | `isaac/phase2/` | 10 of 10 recorded episodes passed; snapshot of commit d7971ec |
| Isaac phase 3: randomized segment demos, batch, open-loop replay, closed-loop runner, segment converter | `isaac/phase3/` | in development; read-only snapshot of commit 191daf9 (2026-12-09) |
| ACT training scripts for the phase 3 data | `isaac/train_p3/` | training in progress; snapshot of commit b288310, no results |
| Isaac Sim notes and traps | `docs/PLAYBOOK.md` | working notebook |

## Results (simulation only, numbers from the folder READMEs and docs)

Gazebo (`gazebo/docs/RESULTS_2026-12-05.md`, `gazebo/docs/decisions.md`, `gazebo/docs/ACT_RESULTS_2026-12-07.md`):

- Scripted policy over the team's skills, with stand-in pegs: 14 of 14 pegs seated over 7 scenes in the third
  version (5 of 8 and 6 of 8 in the first two).
- With the real part shapes: cap 1 locked in dock 2 on the 4th try (58.9 mm deep, 0.9 mm off axis, lug 27 deg);
  cap 3 failed at the level carry.
- Data engine: the scripted expert succeeded in 195 of 264 episodes (74 %). Dataset: 189 successful episodes,
  91,009 frames after idle trimming, 33 scenes.
- ACT trained on that dataset (69K steps): 0 of 6 locks on held-out scenes. It stalled at the expert's pause points,
  where idle frames have action equal to state. A control run with full 100-action chunks brought 1 of 3 caps into
  the port (57.6 mm deep, 2.4 mm off axis), still not locked. This is why phase 3 splits the task.

Isaac phase 1 (`isaac/phase1/README.md`):

- Insertion with a compliant hand: start offsets up to 5 mm seat fully (60 mm); 7 and 10 mm jam at the face.
- Arm-driven insert after a simulated pick: 59.5 mm deep, 0.11 mm off axis, 27.1 deg lock turn. The push force was
  too high (42 to 59 N mean), which phase 2 fixed with effort caps and a force guard.
- Wrist camera model: 2.9 px median error.
- In-hand cap pose: the sim pick overlaps the real cap image with IoU 0.32; the 16 to 22 mm disagreement behind
  it is not resolved.

Isaac phase 2 (`isaac/phase2/README.md`, run rec10b, one start pose, one dock pose):

- 10 of 10 success, 0 rejected. Push 9.1 to 19.5 N (gate 25 N), depth 59.8 to 60.0 mm, lock turn 28.7 to 29.9 deg.
- Episodes pass the format check against the team's real episode (same keys, frame timing and JPEG encoding), and
  the LeRobot features are identical for sim and real.

Isaac phase 3 (`isaac/phase3/README.md`):

- Batch, stage A: 386 of 400 randomized train seeds passed (96.5 %); 7 seeds failed setup at the start IK and left
  no episode. The passing episodes were rendered and converted into the training datasets.
- Closed-loop runner smoke test with the expert's recorded actions: 3 of 3 locks, lag 0. This tests the
  environment side only. No learned policy has been run in closed loop yet.
- gate20b: 20 of 20 randomized segment episodes passed. Max per-step force 19.5 N, lock turn after release at least
  26.2 deg, every locked cap held under a 5 N pull.
- Open-loop replay of the training actions (G1): 10 of 10 locks for both action definitions.
- Segment converter: 9 unit tests; 7 run without data and pass, 2 need recorded episodes and are skipped here.
- Throughput: 16 image episodes per hour live; about 53 per hour with 4 physics processes and one replay renderer.

![Phase 2 expert episode (sim only)](docs/media/phase2_expert_episode.gif)

![Phase 1 versions v0 to v6 at the standoff moment (sim only)](docs/media/phase1_versions_standoff_sim.png)

The phase 3 clip shows three randomized benchmark episodes recorded with the earlier segment expert.

## What you can and cannot run

The fuel-part CAD, the Kinova robot model, the team's pipeline and every real recording are not included. So:

- Runs as-is: the segment converter tests
  (`cd isaac/phase3 && python3 -m unittest discover -s tests -v`; needs numpy and OpenCV).
- Needs the Kinova model (below): every Isaac script, and the Gazebo package.
- Needs your own cap and lock meshes: the Isaac scenes (`isaac/phase1/assets/cad/cap_1.obj` and `lock_2.obj`, plus
  `cap_3.obj` and `lock_4.obj` for v4/v5, then `tools/prep_meshes.py`; see `isaac/phase1/README.md`) and the Gazebo real-part scenes (`gazebo/tools/make_parts.py`).
- Needs a real recording in the team's `ep_record` format: phase 1 checks, the phase 2 expert and the phase 3 setup
  replay real joint angles from `real_ref/data.npz` (keys `t`, `t_sim`, `qpos` [T, 7], `phase`, `phases`; 10 Hz).
  Phases 2 and 3 read their own `real_ref/` and `assets/meshes/`: symlink them from phase 1.
- Needs the ROS 2 package `refuel_grasp_hw` from the team's repository (the `ra` skills, `arm_services`,
  `episode_recorder`): the Gazebo batch scripts, data engine and ACT evaluation call it. It is not included, so
  `gazebo/` is reference code.

## Requirements

- Isaac parts: Linux, an NVIDIA RTX GPU, Isaac Sim 6.2 installed with pip into a Python 3.12 environment (NVIDIA's
  pip index), plus `numpy scipy pyyaml opencv-python matplotlib imageio`. The launchers set
  `OMNI_KIT_ACCEPT_EULA=YES`, so running them means you accept NVIDIA's Isaac Sim license terms.
- Gazebo part: ROS 2 Humble, Gazebo Fortress, MoveIt 2, Kinova's `ros2_kortex` (`kortex_bringup`,
  `kortex_description`, `kinova_gen3_lite_moveit_config`).
- Learning tools: a separate venv with LeRobot 0.4.4 (`ACT_VENV`).

## Environment variables

| variable | meaning |
|---|---|
| `ISAAC_ENV` | prefix of the Isaac Sim 6.2 env (launchers run `$ISAAC_ENV/bin/python`) |
| `REFUEL_ASSETS` | folder with `gen3_lite/gen3_lite_2f.urdf`, `gen3_lite/meshes/`, `gen3_lite/gen3_lite_2f/gen3_lite_2f.usda` |
| `REAL_EPISODE` | folder of a real recording, only for the fit and comparison tools |
| `ACT_VENV` | prefix of the LeRobot / ACT venv |
| `GPU` | GPU index per run; defaults (1) match the 3-GPU machine this was built on, use `GPU=0` on a single GPU |
| `TIMEOUT`, `LOG`, `NOWAIT` | optional, for the phase 2 and 3 launchers (`LOG` also for phase 1's `run.sh`) |
| `PHASE1_REPO` | only for `tools/resync_phase1.sh` |
| `DATASET_DIR`, `TRAIN_DIR` | converted segment datasets and training outputs, for `isaac/train_p3` and some phase 3 jobs |
| `KINOVA_REFUEL_SIM_TOOLS` | where `to_lerobot.py` lives for `tools/lerobot_adapter.py` (default: `gazebo/tools`) |

## Robot model

The Kinova URDF, meshes and USD are not redistributed. Get them from Kinova's
[ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex) (`kortex_description`):

1. Generate the URDF from `kortex_description/robots/gen3_lite_gen3_lite_2f.xacro` with `xacro`, save it as
   `$REFUEL_ASSETS/gen3_lite/gen3_lite_2f.urdf`, copy the meshes to `$REFUEL_ASSETS/gen3_lite/meshes/` and point the
   mesh filenames at `meshes/<name>.STL`.
2. Convert it with the converter that ships with Isaac Sim 6.2 (`urdf-usd-converter` 0.3.2):
   `$ISAAC_ENV/bin/urdf_usd_converter $REFUEL_ASSETS/gen3_lite/gen3_lite_2f.urdf $REFUEL_ASSETS/gen3_lite/gen3_lite_2f`.
   The scenes expect `gen3_lite_2f/gen3_lite_2f.usda`; rename the primary file if needed. The exact command used
   for the original asset was not recorded, so treat this as a starting point.

The Gazebo package uses `kortex_description` directly through `urdf/gen3_lite_refuel.urdf.xacro`.

## How to run

Isaac (details in each phase README):

```bash
export ISAAC_ENV=/path/to/isaac-sim-6.2-env REFUEL_ASSETS=/path/to/assets
cd isaac/phase1 && GPU=0 ./run.sh build_scene.py --version v0_real && GPU=0 ./run.sh insertion_check.py --version v0_real
cd ../phase2 && GPU=0 ./run.sh expert.py --render 1 --seeds 0 1 2 --tip_clearance_mm 2 --out out/v0_real/episodes
cd ../phase3 && GPU=0 ./run3.sh build_scene.py --version v0_real
GPU=0 ./run3.sh segment.py --render 1 --lagtest --mode train --seeds 1 2 --out out/v0_real/rec
GPU=0 ./run3.sh rollout.py --render 0 --episodes out/v0_real/rec/seg_train_s000001 --out out/v0_real/g1
nice -n 19 $ACT_VENV/bin/python tools/to_lerobot_segment.py --episodes out/v0_real/rec/seg_train_s* --root /tmp/seg_ds
```

Gazebo (a ROS 2 package; build it in a colcon workspace next to `ros2_kortex` and the team's `refuel_grasp_hw`):

```bash
scene_gen --seed 1 --out gazebo/worlds/scene_1.sdf          # generate a world (no worlds are shipped)
ros2 launch kinova_refuel_sim sim.launch.py world:=$PWD/gazebo/worlds/scene_1.sdf
python3 gazebo/tools/data_engine.py --worlds 1 2 3 --per-world 10 --out ~/kinova_demos/sim
$ACT_VENV/bin/python gazebo/tools/to_lerobot.py --src ~/kinova_demos/sim --skill insert_lock --root ~/kinova_datasets/insert_lock
$ACT_VENV/bin/python gazebo/tools/act_server.py --ckpt <checkpoint>/pretrained_model
python3 gazebo/tools/act_eval.py --worlds 101 102 --per-world 5 --out act_eval.jsonl
```

The Gazebo tools expect the workspace at `~/kinova_sim_ws` with launcher scripts in `~/kinova_sim_ws/runs/`
(`env.sh`, `start_refuel.sh`, `stop_sim.sh`); those scripts are not included. `python3 gazebo/tools/make_textures.py`
regenerates the procedural textures for the `--look real` demo scenes.

## Not included, and why

- Fuel-part CAD and every mesh or size table derived from it (`models/fuel_parts`, `assets/cad`, `assets/meshes`):
  not mine to publish. Renders and some dimensions in the READMEs show the parts.
- Kinova URDF, meshes and USD: get them from Kinova (above).
- Everything in the team's repository (`refuel_grasp_hw`: perception, the `ra` skills, `arm_services`, the
  episode recorder, the payload check). It is not mine to publish.
- All real data: the team's real recording (`real_ref/`), real camera frames, comparison sheets that show real
  frames, and the fit output files computed from those frames. The fitted numbers themselves are kept in
  `scene_cfg.yaml`, tagged `[FIT]`.
- Run outputs, logs, USD scenes, datasets, checkpoints, recorded episodes, environment freezes and internal reviews.

## Credits

- Author: Harsh Chhajed. Co-author: Harsh Shah ([@hds3304](https://github.com/hds3304)).
- The vision-based pipeline (ArUco + PBVS) and the real-robot setup belong to my friend Harsh Shah's course team:
  Anshul Raje, Shreehan S Kate, Harsh Shah and Eda Guven. This project adapts their pipeline for simulation and imitation learning. Parameters
  marked `[TEAM]`, `[REAL]` or `[FIT]` in the Isaac `scene_cfg.yaml` files (hand-eye calibration, tag layout, joint angles,
  gripper values, phase timings) and the wrist-camera mount in `gazebo/urdf/gen3_lite_refuel.urdf.xacro` came from
  the team's lab setup and their recorded run.
- Gen3 Lite description and `kortex_bringup`: Kinova, [ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex).
  `gazebo/launch/sim.launch.py` and `gazebo/launch/sim_moveit.launch.py` are adapted from PickNik-copyrighted,
  Apache-2.0 launch files in ros2_kortex (`kortex_sim_control.launch.py`, the Gen3 Lite MoveIt `sim.launch.py`).
  `gazebo/config/ros2_controllers_sim.yaml` is adapted from `kortex_description` (BSD).
- ACT training and datasets: [LeRobot](https://github.com/huggingface/lerobot) 0.4.4.
- Simulators: NVIDIA Isaac Sim 6.2, Gazebo Fortress.

## License

MIT (see `LICENSE`), except `gazebo/`, which is Apache-2.0 (`gazebo/LICENSE`): its `package.xml` declares
Apache-2.0 and its launch files are adapted from Apache-2.0 files in ros2_kortex. `gazebo/config/ros2_controllers_sim.yaml`
is adapted from BSD-licensed `kortex_description`. Third-party assets you download keep their
own licenses.
