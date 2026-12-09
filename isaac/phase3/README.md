# Refuel env, Phase 3: randomized segment demos for the hybrid policy (Isaac Sim 6.2)

The owner's split (12-08): a scripted sequencer does search, pick, carry and coarse align; a learned ACT policy does
only standoff -> insert -> lock (+30 deg) -> release. Phase 3 records that SEGMENT from randomized starts, with every
listed review axis randomized per episode, and adds tools for the review gates (G1 open-loop replay, held-out sets).

Read-only snapshot of the phase 3 git repo at bb107c6 (2026-12-08, still in development).

Public copy: `out/`, `sheets/` (except `sheets/dev4/`), `real_ref/`, `env/`, `assets/cad/`, `assets/meshes/` and the
internal review notes are referenced below but NOT included. See the top-level README for what you need to supply.

Phase 2 base: `PHASE2_BASE.txt` (rsync copy, md5 list, re-sync notes). Copied phase 2 files stay as copied (their README: `phase2/README.md`); phase 3 is in
new files.

Status: AT THE REVIEW GATE, not self-approved. Results below.

## How to run (tmux `kinova_p3_*`)

```
GPU=1 ./run3.sh build_scene.py --version v0_real                         # scene -> out/v0_real/refuel_scene.usd
GPU=1 ./run3.sh segment.py --render 0 --mode train --seeds 1 2 3 --out out/v0_real/dev1      # physics only
GPU=2 ./run3.sh segment.py --render 1 --lagtest --mode train --seeds 1 2 --out out/v0_real/rec # with images
GPU=1 ./run3.sh rollout.py --render 0 --episodes EP... --out out/v0_real/g1_x                  # G1 replay
GPU=2 ./run3.sh render_replay.py --render 1 --looks 0 1 2 --episodes EP... --out OUT           # split method
GPU=2 ./run3.sh tools/replay_video3.py --prefix NAME --episodes EP... --out DIR                # demo videos
python3 eval_sets.py                                                       # held-out seeds + command lines
python3 seg_data.py [--real] EP...                                         # recorder-time train stats
nice -n 19 $ACT_VENV/bin/python tools/to_lerobot_segment.py --episodes EP... --root DIR [--ahead 1]  # dataset
nice -n 19 $ACT_VENV/bin/python -m unittest discover -s tests -v       # converter tests
```

`run3.sh` = phase 2 `run.sh` plus `NOWAIT=1` (a parallel group runs the 3x-free check once, `tools/gpu_free.sh`).
GPU 1 renders black: physics-only runs there, every image run on GPU 2.

## Files (new in phase 3)

| file | what |
|---|---|
| `p3env.py` | Isaac env for every phase 3 script: common flags, scene, phase 2's `Ep.substep / tick / render_frame` (marked COPY), a `recording` flag (setup ticks: same physics and 0.1 s assert, no frame), camera draw on the images, `new_episode` (dock -> reset -> C1 + probe -> look -> warm-up) |
| `randomize.py` | sampling only (numpy): `phys` (dock, in-hand, start error, estimate-bias seed) from the seed, `look` (light, materials, cap colour, tags, camera, clutter) from (seed, look id); modes train / zero / nominal / notag / heldout_look / shifted |
| `look_apply.py` | puts a draw on the live stage: dock transform (the box keeps its foot on the table), skins on the box / panel faces, surface materials, lights, tags, buzzer, wrist camera, clutter; `look=None` restores v0_real |
| `seg_setup.py` | not recorded: arm placed at phase 2's pre-grasp, phase 2's physical pick, carry on the real waypoints, move to the randomized start |
| `seg_contact.py` | recorded expert: align, insert, lock, release (phase 2's loops without the dwells), one controller for the segment |
| `seg_checks.py` | collider probe in the episode's dock frame (moved, yawed dock) |
| `seg_data.py` | recorder-time train view written into data.npz (dwell trim 3e-4, action 3 kept frames ahead, idle-share gate) |
| `seg_convert.py` | converter rules (numpy + OpenCV): segment window, idle trim on joints + gripper + image, state / action, per-episode stats |
| `tools/to_lerobot_segment.py` | LeRobot 0.4.4 dataset from sim or real episodes (same features); `tests/test_seg_convert.py` |
| `segment.py` | the recorder: episodes, gates, labels |
| `rollout.py` | G1: same seed -> same start, training actions open loop, lock verdict |
| `render_replay.py` | split method: renders physics-only episodes under 1-3 looks; `--match` compares with live JPEGs |
| `eval_sets.py` | held-out seeds (900000+): nominal, notag, heldout_look, shifted |
| `tools/make_tex3.py` | 24 procedural textures + white + ArUco ids 5-19 (generated locally with OpenCV) |
| `tools/replay_video3.py` | phase 2's replay video + the episode's dock and look |
| `jobs/*.sh` | dev1, g1_dev, bench_live (N parallel live processes), bench_split (physics in N processes, replay render), gpu2_queue |

## Episode

ep_record as in phase 2 (`tools/format_check.py`), one folder per episode, frame 0 = the randomized start.
- `data.npz`: phase 2 keys + `train_keep` [T] bool and `train_action` [T,7] (NaN where dropped). Phases: align and
  insert = `insert`, then `lock`, `release`.
- `labels.steps`: align, insert, lock, release (`[name, ok, seconds, text]`); `labels.sim.setup_steps`: the pick.
- `labels.sim.rand`: the full draw (`phys` + `look`); `start_true`: the realised start error; `controller`; `train`
  (kept frames, idle share); all phase 2 gate fields; `wall_s`.
- `_sim_truth/<ep>.npz` adds `q_full` (every joint, for the replay renderer).

## Segment mode

- Start: the cap is picked physically (phase 2's path from the pre-grasp; the only shortcut is placing the arm in
  free space above the untouched cap), carried on the real waypoints, then the arm moves to the nominal standoff (tip
  50 mm out on the axis) plus the start draw. The realised start matches the draw within ~0.1 mm / 0.01 deg.
- Expert (phase 2 review must-fix 4, `seg_contact.insert`): from the start it advances at a per-episode speed
  (2-5 mm/s) and pulls the lateral error down only to a per-episode deadband (0.5-4 mm); above the 2.3 mm radial
  clearance the cap meets the fillet or bore wall, then the expert drops the deadband to 0.3 mm and corrects while the
  guard holds the push. The estimate = truth + per-episode bias + per-tick noise (0.3 mm, 0.1 deg). Keying gate on that
  noisy estimate 5 mm before the face (lug 3 deg, lateral 4 mm); a failure is logged and the expert re-centres. Lock
  0.3 s after floor contact: +30 deg about the axis, min-jerk, target backed off 1 mm (a preloaded lock froze under
  the guard). The push slows to 2 mm/s in the last 3 mm before the floor. Release: open 0.7 s, 10 cm back-out. No
  fixed step windows.
- One controller for the whole recorded segment, insert through release: arm effort caps x0.3 (per-episode draw
  0.25-0.35 since the physics randomization, logged in labels.sim.controller) and the 12 N
  true-push guard. rollout.py uses the same, so G1 tests the action definition, not a controller switch.
- Gates (labels.sim.reject_reasons): force on the cap, axial AND lateral, <= 25 N in every recorded step (normal
  forces only, no friction); in-hand grip gate -> start and start -> end of lock 2 mm / 3 deg; close split into
  centring (close start -> fingers stalled, 8 mm / 5 deg) and lift slip (fingers stalled -> grip gate, 1 mm / 1 deg),
  table force 30 N; idle share < 5 %. Entry-face lateral is logged only (wall contact is wanted now).
- Success: depth >= 56 mm and turn >= 25 deg at the lock end, and post-release (`seg_contact.post_release`): 1 s after
  the back-out depth >= 56 mm, turn >= 25 deg (spring-back), cap still, lock normal force >= 0.3 m g, then a 5 N pull
  out along the axis for 1 s (not recorded): the cap must come to rest (< 0.05 mm over the last 0.5 s) at >= 50 mm.
  The lug groove has 4.8 mm of axial play, so a locked cap stops at about 53.6 mm; without the lock turn
  (`NEG_CONTROL=1`) the same pull drags it 125 mm out.

## Randomization (review section 3 table)

| axis | range | stream |
|---|---|---|
| start error | lateral +-6 mm per axis, axial +-10 mm, tilt +-2 deg, roll +-3 deg | phys |
| expert | push speed 2-5 mm/s, lateral deadband 0.5-4 mm | phys |
| in-hand | along pad -16..0 mm, yaw +-3 deg; toward palm drawn 0..16 mm but the 2 mm fingertip clearance rule sets the applied height (-3.2 mm), so it is effectively fixed | phys |
| dock pose | x, y +-30 mm, z +-10 mm, yaw -10..+6 deg. Not +-10: above about +6 deg the start pose needs joint_4 past its -149 deg limit on the real arm branch (dev2 seed 8 stalled 40 mm off; offline sweep of 300 draws: 32 of 68 above +6 deg out of reach, none below). The real arm has the same limit | phys |
| light | dome + rect key (+0-2 sphere lights), intensity 0.4-2.5x (log-uniform), 3000-6500 K, key az 0-360 / el 25-85 deg, exposure +-0.5 EV | look |
| materials | table, box (+ front / top skins), panel (+ front skin), floor: 60 % one of 20 train textures x tint, else plain; walls, props plain; roughness 0.2-0.95 | look |
| cap | head blue +-15 deg hue in 80 %, else any hue; body grey 0.40-0.65 | look |
| tags | dock and cap tag each independently: 34 % real, 33 % off, 33 % random id 0-19, size 0.7-1.3x (cap 0.7-1.0x), shift +-30 mm (dock); buzzer on/off. Owner 12-08: dock tag off >= 30 %, random >= 30 %, real <= 40 % (5000 draws: 33.6 / 32.9 / 33.4 %). The no-tag held-out set (`notag`) stays a separate eval | look |
| camera | hand-eye +-2 deg and +-10 mm per axis, fx +-5 %, cy +-8 px (640x480), delay 0-2 frames, noise sigma 2-6, JPEG round trip q 70-95 | look |
| clutter | 0-3 boxes, visual only: table (x 0.22-0.55, y -0.50..0.15) or the dock box top beside the lock | look |
| physics | cap mass 0.08-0.12 kg, friction scale 0.8-1.2 on the cap and lock materials (static and dynamic, around [ASSUMED] 0.35 / 0.30) and 0.8-1.1 on the finger pads (1.0 / 0.9), gripper effort 1.5-2.5 N m (2.0), compliance = segment arm effort-cap scale 0.25-0.35 (0.3); held-out sets use the nominal values | phys |
| not done | bore radius, dock give (foam) | need mesh scaling / a compliant dock |

## Training view (owner decisions 12-08)

- Action = arm qpos 3 KEPT frames ahead (0.3 s) + the binary `cmd_grip` there; `--ahead 1` (next kept qpos) is kept
  behind a flag. Near-zero actions (|action - state| < 1e-3 rad) among kept frames: 0.5-0.8 % with 3 ahead, 15-18 %
  (real, phase 3) with next qpos, the stall trap. Both definitions passed G1 10/10.
- State gripper binarized at 0.36; idle trim and segment cut as in `seg_convert.py`.

## Results (12-08, at the review gate)

Phase 2 review must-fixes (REVIEW_phase2.md section 5), evidence:

| # | must-fix | done | evidence |
|---|---|---|---|
| 1 | success = turn after release + retention | turn >= 25 deg 1 s after the back-out (vs the lock-start pose) + 5 N pull for 1 s | gate20: turn after release 26.3-29.9 deg; pull: all 20 locked caps stop 4.7-5.0 mm out at 53.6-53.8 mm (rest < 0.001 mm); negative control without the turn: dragged 125 mm out |
| 2 | guards + force gates through lock and release | caps x0.3 + 12 N guard from frame 0 to the end of the release; axial and lateral gated per step | gate20: max per-step force 4.9-21.0 N, none over 25 N (`force_peaks_per_step_N`) |
| 3 | close gate split | centring 8 mm / 5 deg, lift slip 1 mm / 1 deg | gate20: centring 4.4-5.0 mm / 0.5-1.3 deg, lift slip 0.003-0.14 mm |
| 4 | segment expert | deadband approach, wall contact + correction, noisy keying gate, 0.3 s floor hold, 2-5 mm/s, min-jerk lock | gate20: 20/20 pass, 11/20 wall contact; keying gate failed once (s1003, 4.1 mm > 4 mm, re-centred); idle share 0-0.33 % |
| 5 | G1 open-loop replay | rollout.py, new success rule | 10/10 locks with action = qpos 3 kept frames ahead, 10/10 with action = next kept qpos (gate20 s1000-1009); start state bit-identical |
| 6 | Isaac segment converter | `tools/to_lerobot_segment.py` + `seg_convert.py`: segment from phase marks + labels.steps, idle trim on joints (3e-4) + gripper + image change, state gripper binarized at 0.36, action = qpos 3 kept frames ahead (default, owner 12-08; `--ahead 1` = next kept qpos) + binary gripper command | 9 unit tests pass (`tests/test_seg_convert.py`); real_team_001 1061-1618 557 frames, 5.4 % removed; rec10b 1061-1619 558 frames each, 19.5 % removed (the 8.5 s floor hold); phase 3 0-492 / 0-482, 4.4 % removed; LeRobot features identical for real, rec10b and phase 3 |

Throughput (segment episodes of 37-68 s sim; old expert for the benchmark runs, new expert for gate20):

| method | setup | episodes/h | 0.1 s dt + lag 0 | notes |
|---|---|---|---|---|
| live, 1 process, GPU 2 | bench live_1 | 16.1 | yes (lag test lag 0) | 2/2 success, 2.5 GB GPU 2 |
| live, 2 processes, GPU 2 | bench live_2 | 0 | NO: lag test lag 1 in both | both refused at start |
| live, 3 processes, GPU 2 | bench live_3 | 30.0 | NO: lag test passed at the start, but seed 500 frames 1-2 and 406-470 match the serial run one frame LATER | 7.7 GB GPU 2; not usable |
| physics only, 4 processes, GPU 1 (CPU PhysX) | split_4 physics | 88 | dt yes, no images | qpos bit-identical across runs and process counts |
| physics only, 6 processes | split_6 physics | 80 | dt yes | CPU saturated (load 38+ on 32 threads) |
| replay render, 1 process, GPU 2 | split_4 render, 16 renders | 52.9 renders/h | match: RESULT_MATCH | 67 s per 496-frame render |

Split method = 4 physics processes (88/h) feeding 1 render process (53 renders/h): 53 image episodes/h with one look
per trajectory, about 3.3x live serial. Only valid if the replay frames match live frames (match test below).

G1 open-loop replay (rollout.py, new success rule): gate20 s1000-1009 10/10 locks with action = qpos 3 kept frames
ahead, 10/10 with action = next kept qpos; start state bit-identical (0.0 deg, 0.0 mm). Earlier expert: dev 4/4, 9/9.

Held-out sets (eval_sets.py, seeds 900000+), one physics-only episode each: nominal, notag and shifted pass;
heldout_look s902000 rejected: 30.5 N axial for one physics step at floor contact at 4.8 mm/s (the gate works; see
open problems). Images of these sets are not rendered yet.

Rerun with the owner decisions (12-08, 21:16-21:48; 2 mm/s in the last 3 mm, physics randomization, tags 34/33/33):
gate20b 20/20 pass, 11/20 wall contact, max per-step force 19.5 N, turn after release >= 26.2 deg, pull: all at rest
>= 53.6 mm, centring <= 5.1 mm, lift slip <= 0.14 mm, idle <= 0.75 %. Held-out s902000: 30.5 -> 18.4 N, pass.
G1 on gate20b s1000-1009: 10/10 locks (3 ahead) and 10/10 (next qpos), start bit-identical.

Split renderer bug (fixed 12-08): the kinematic cap posed through the rigid-body view did not move, so replayed wrist
frames had no cap (bench match: wrist mean diff 19.4 vs live, ext 1.6). It is now posed through its USD xform, as in
phase 2's replay_video.py. The split_4 render TIMING stands; its images are invalid.

RESULT_IMAGES

## Open problems

- Floor impact: one 30.5 N single-step axial peak at 4.8 mm/s (eval heldout_look s902000) before the fix; the expert
  now pushes at 2 mm/s in the last 3 mm (owner 12-08). NOT YET RUN: recheck s902000 and rerun gate20 when the server
  is back. (Both were done later the same night: see gate20b above.)
- Parallel live rendering breaks lag 0. Only one render process on GPU 2 at a time; the lag test at start does not
  catch mid-episode lag. The replay renderer has the same frame procedure; its match against live decides the split.
- md5 of a fixed seed differs between runs (path tracer + denoiser): replay vs live is compared by pixel difference.
- Dock yaw limited to -10..+6 deg (real-branch joint_4 limit at the start); the real arm has the same limit.
- Physics randomization added offline (12-08), first run in gate20b above. Bore radius
  and dock give are still not randomized (need mesh scaling / a compliant dock).
- The close centring (4.4-5.0 mm) is the replayed real grasp missing the sim cap by a fixed amount, as in phase 2.
- Forces are normal-only (contact force matrix, no friction), as in phase 2.
