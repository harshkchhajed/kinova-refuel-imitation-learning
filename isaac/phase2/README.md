# Refuel env, Phase 2: scripted expert and recorder (Isaac Sim 6.2)

A scripted expert picks cap 1, inserts it into dock 2 and locks it, in the real team pipeline's step order and timing
(real_team_001). A recorder writes every episode in the real `ep_record` layout, so the existing tools read sim and
real episodes the same way. Phase 2 is a copy of phase 1 plus new files. It never edits `phase1/`.

Snapshot of the phase 2 git repo at d7971ec. Phase 1 base: `PHASE1_BASE.txt` (1ee9e95, synced with
`tools/resync_phase1.sh`).

Public copy: `out/`, `sheets/` (except `sheets/dev4/`), `real_ref/`, `env/`, `assets/cad/`, `assets/meshes/` and the
internal review notes are referenced below but NOT included. See the top-level README for what you need to supply.

Status (12-08): 10 recorded v0_real episodes (`out/v0_real/episodes/`, run rec10b), 10 of 10 success, waiting for the
independent review. Not self-approved.

Scope, plainly: ONE cap start pose (the real one), ONE dock pose, ONE scene version (v0_real), one cap. The non-contact
steps replay the real joints of one real episode, so every sim episode has the same search, servo and carry motion; the
episodes differ only in the pad-y grasp offset and the pose-estimate bias. This is a format and pipeline proof plus a
first sim-vs-real comparison, not a training dataset. Randomization is phase 3.

## How to run (inside tmux `kinova_p2_*`)

```
GPU=1 ./run.sh build_scene.py --version v0_real                  # scene -> out/v0_real/refuel_scene.usd
GPU=1 ./run.sh expert.py --render 0 --seeds 0 1 2 --tip_clearance_mm 2          # physics only (dev)
GPU=2 TIMEOUT=10800 ./run.sh expert.py --render 1 --lagtest --seeds 0 ... 9 --tip_clearance_mm 2 --out out/v0_real/episodes
bash jobs/videos.sh rec10b out/v0_real/episodes/isaac_*           # demo videos, GPU 2
bash jobs/smoke_rec.sh                                            # lag test + 50 frames of seed 0 (check before a recording)
```

- GPU 1 renders black headless (phase 1 probe: host annotator, cuda annotator and viewport capture all black).
  Physics-only runs go on GPU 1, image runs on GPU 2.
- `run.sh` waits until the chosen GPU has had no compute process for 3 checks 20 s apart (one Isaac process per GPU;
  a chain of runs leaves only second-long gaps). It pins CPUs 1-15,17-31.
- `run.sh` takes its exit code from the log (`tools/exit_from_log.sh`). Kit swallows Python exceptions and exits 0;
  the expert prints `[expert] exit_code N`, and any Traceback counts as 1. Tested with `--force_error` (exit 1).
- Job scripts in `jobs/` (dev1-dev6, rec10, rec10b, smoke, probes, video jobs). From rec10 on, every job ends with
  `jobs/videos.sh <run prefix> ...`. The recorder writes `<name>.partial` and renames it when the episode is finished.

## Files

| file | what |
|---|---|
| `expert.py` | the expert state machine, episode loop, recorder calls, gates, labels |
| `contact_steps.py` | insert and lock (closed loop, push guard, effort caps) |
| `scene_checks.py` | C1 collider state vs the built USD, raycast probes (table, box, panel, lock floor and bore wall), annotator lag test |
| `p2lib.py` | real step windows, residual replay, URDF FK/IK, cap and port metrics, pose-estimate bias, fingertip clearance |
| `recorder.py` | `ep_record` writer: data.npz, meta.json, wrist/ and ext/ JPEGs, `_sim_truth/`, `_videos/` |
| `tools/format_check.py` | sim episode vs real_team_001: keys, dtypes, phases, meta fields, image counts, JPEG tables |
| `tools/lerobot_adapter.py` | runs the unchanged `to_lerobot.py` on episodes without a sim world (real or Isaac) |
| `tools/episode_stats.py` | success / reject table, C7 and C8 per step, joint overlay plot, joint-step histograms |
| `tools/contact_sheet.py` | wrist frames per step, real vs sim |
| `tools/replay_video.py` | demo video: kinematic replay, overview + wrist, overlay, H.264 |
| phase 1 files | `build_scene.py`, `common.py`, `fk.py`, checks, `scene_cfg.yaml`, `versions/`, `assets/`, `real_ref/` (unchanged copies) |

## Episode format

Same layout as real_team_001 (checked by `tools/format_check.py`):

- `<ep>/data.npz`: `t` f8 (s since start, SIM time), `t_sim` f8 (sim clock), `qpos` f8 [T,7], `phase` i2, `phases`
  <U7 (`none pick carry insert lock release`, same indices as real). Extra: `cmd_q` [T,6] (commanded joints) and
  `cmd_grip` [T] (binary gripper command), the field names of the current ep_record.
- `<ep>/meta.json`: the real fields (`name t0_wall frames seconds rate_hz image_size topics labels joints`).
  `labels.steps` = `[name, ok, seconds, text]` like real. `labels.sim` holds every sim number (C10).
- `<ep>/wrist/`, `<ep>/ext/`: BGR, `cv2.resize` INTER_LINEAR to 320x240, JPEG quality 90.
- Gripper channel: `qpos[:,6]` = measured `right_finger_bottom_joint` clipped to [0, 0.85]; `cmd_grip` = binary command
  (phase 1 `dataset` decision). The real file keeps raw values (-0.055 when open).
- Outside the episode folder: `_sim_truth/<ep>.npz` (cap and hand poses, in-hand pose, contact forces at every physics
  step) and `_videos/<ep>.mp4` (wrist | ext from the JPEGs).
- Sampling: 12 physics steps (120 Hz, `world.step(render=False)`) per frame, timed in sim time, then 3 `world.render()`
  calls; the images are read after the 3rd. Three traps found on 12-08:
  - the RTX annotator returns the frame from 2 render calls earlier (lag test: B1 = B2 = old pose, B3 = new pose), so
    one render per frame recorded images 2 frames (0.2 s) behind qpos;
  - `world.step(render=True)` steps physics 0-2 times per call: rendering on the 12th step gave 11 steps per frame
    (rec10, t spacing 0.0917 s); 3 extra render steps gave 14 (rec10b first try). `tools/render_probe.py` measured
    `world.render()` at 0 physics steps, 0 sim time, 0 joint change, lag 0;
  - a teleported joint reaches the renderer only through a physics step (the lag test settles with 12 steps first).
  Every frame is checked for exactly 12 physics steps (physics callback) and 0.1 s of sim time, else the run fails.
  `--lagtest` steps joint_1 at frame 3 and fails the run unless the first changed JPEG is frame 3 and every frame is
  0.1 s. rec10b: image change per frame [0.09, 0.12, 17.69, 1.36, ...], first change at frame 3, lag 0, dt 0.1 s.
  The first rec10 episode (lag 2, 11 steps per frame) is kept in `out/v0_real/episodes_lag2_ref/` for reference only.

## The expert

Steps and windows come from real_team_001: open_gripper, search, localize, servo, approach, close_and_lift, grip_gate,
grasp_home, carry, align, insert, lock, release, lock_home. Each step lasts the real number of frames unless a closed
loop needs longer.

- Non-contact steps replay the real measured joints plus a min-jerk residual that ends on a sim target. IK is seeded
  from the real frame, so the arm stays on the real branch, with real speeds and dwells (C7, C8). The carry passes the
  real grasp-home waypoint (frame ~850).
- Pose estimate: the expert sees the cap through a fixed per-episode bias (lateral +-1 mm, axial +-0.5 mm, tilt and
  roll +-0.5 deg), like the team's tag-based PBVS. All metrics and gates use the TRUE pose. Without it, align and insert
  converged to under 1 um and the cap never touched the lock.
- Align: closed loop on the measured joints and the estimated cap pose, until the estimate is within 1.2 mm and
  0.6 deg, held 0.5 s (C2). The true error is logged next to it.
- Insert: keying gate, then 3 mm/s on the axis to the floor (the real insert reaches -60.3 mm). Compliance stand-ins:
  arm effort caps x0.3 during the push, and a true-push guard checked at every physics step that freezes the command at
  the measured joints above 12 N. At first floor contact the command is reset to the measured pose (no stored spring).
- Lock: +30 deg about the port axis in 3.0 s (the real joint_6 move). Release: open, back out 10 cm on the axis.

### Grasp height [GEOMETRY-CONSTRAINED, pending lab photo]

`--tip_clearance_mm 2` replaces phase 1's in-hand range `toward_palm_z: [0, 16] mm` until lab item 1 (photo of cap 1
in the closed gripper with a ruler). With the real grasp joints, the lowest point of the closed fingertips sits at cap
z 137.9-138.8 mm, 1.2-2.1 mm below the head block (140 mm), where the cap's 30 mm flange starts. Any grasp deeper toward
the palm closes the fingers onto the flange: dev5 saw 23-128 N on the table, the cap tilted 1.5-2.2 deg and the hand
was pushed up 6.5 mm. The expert now raises the grasp until the fingertips clear the head bottom by 2 mm (about 7.5 mm
for typical draws). In rec10b the applied toward-palm offset is -3.22 mm in all 10 episodes: the z draw is fully
overridden, every grasp has the same height, and only the pad-y offset varies). The pad-y draw `[-16, 0] mm` is kept. Each
episode logs the sampled and applied values in `labels.sim.grasp_height`. Phase 1's image fit wants the cap 16 mm
DEEPER in the hand, which the CAD geometry does not allow: the same conflict as phase 1's 16-22 mm open item.

## Gates (labels.sim.reject_reasons)

| gate | rule | source |
|---|---|---|
| C1 colliders | live stage = built USD, all dock colliders on, raycast probes within 0.5 mm; else the episode is not saved | review C1 |
| push | true contact force on the cap (lock + box + panel) along the port axis <= 25 N at every physics step | C3 |
| in-hand, carry | grasp point (head centre) <= 2 mm and <= 3 deg, grip gate -> standoff | C3 |
| in-hand, insert | same, standoff -> end of lock | C3 |
| entry face | true tip <= 2 mm off the axis when it crosses the entry face | C3 |
| close | table force while closing <= 30 N; close -> grip gate shift <= 5 mm / 5 deg | dev5 |
| success | on the CAP: depth >= 56 mm and turn >= 25 deg at the end of the lock, still seated after release | C4 |
| lock contact | 1 s after the back-out: lock normal force >= 0.3 m g, cap motion < 0.05 mm, depth >= 56 mm | dev5-6 |

Friction caveat: PhysX's contact force matrix reports NORMAL forces only (no friction). So:
- the lock check is a contact test, not a weight balance (a cap resting in the groove read 0.6-1.8 N for 0.98 N weight);
- the push number at the floor is correct (the floor normal is the port axis), but it leaves out friction drag on the
  bore wall.

## Results (rec10b, 12-08)

Files (not included): `out/v0_real/report/`: `episode_table.md`, `episode_stats.json`, `joint_overlay.png`,
`joint_step_hist.png`, `contact_sheet_wrist.jpg` (real | s000 | s005), `contact_sheet_ext.jpg`, `format_s00*.json`,
`lerobot_check.json`. Videos: `out/v0_real/videos/rec10b_*.mp4` (overview + wrist replay, overlay) and
`out/v0_real/episodes/_videos/*.mp4` (wrist | ext from the recorded JPEGs).

**Outcome: 10 of 10 success, 0 rejected.** Per episode (true pose unless marked):

| seed | push N | floor stop N | keying gate tip mm | align est mm / deg | depth mm | turn deg | after release mm | in-hand insert+lock mm / deg | pad-y mm |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 9.1 | 9.1 | 1.15 | 0.002 / 0.001 | 59.8 | 29.9 | 58.5 | 0.06 / 0.06 | -5.8 |
| 1 | 17.2 | 8.8 | 0.97 | 0.001 / 0.000 | 60.0 | 28.8 | 58.4 | 0.42 / 1.09 | -7.8 |
| 2 | 10.2 | 10.2 | 0.84 | 0.001 / 0.000 | 59.9 | 29.8 | 58.5 | 0.05 / 0.06 | -11.8 |
| 3 | 13.4 | 13.4 | 0.83 | 0.001 / 0.000 | 60.0 | 29.9 | 58.5 | 0.04 / 0.04 | -14.6 |
| 4 | 19.5 | 14.1 | 0.87 | 0.004 / 0.001 | 60.0 | 28.7 | 58.4 | 0.36 / 1.15 | -0.9 |
| 5 | 15.3 | 15.3 | 0.99 | 0.002 / 0.000 | 60.0 | 29.8 | 58.5 | 0.08 / 0.04 | -3.1 |
| 6 | 13.7 | 13.7 | 1.01 | 0.000 / 0.000 | 60.0 | 29.8 | 58.5 | 0.04 / 0.06 | -7.4 |
| 7 | 13.9 | 13.9 | 0.68 | 0.002 / 0.001 | 59.8 | 29.9 | 58.5 | 0.07 / 0.06 | -6.0 |
| 8 | 15.1 | 15.1 | 0.94 | 0.001 / 0.001 | 60.0 | 29.9 | 58.7 | 0.05 / 0.04 | -10.8 |
| 9 | 14.5 | 14.5 | 0.71 | 0.004 / 0.001 | 59.8 | 29.9 | 58.4 | 0.08 / 0.05 | -2.1 |

- Push (true contact force, max over every physics step) 9.1-19.5 N, under the 25 N gate. The peak is the floor contact
  (stop force 8.8-15.3 N); the 12 N guard paused the advance in no episode (`force_pauses` 0).
- Align: the ESTIMATE converges to under 0.005 mm; the TRUE error equals the bias (0.68-1.15 mm, 0.12-0.59 deg), like
  the real 1.4 mm. The true tip crossed the entry face 0.68-1.15 mm off the axis (C3 gate 2 mm). The spread is
  narrower than the 0-1.41 mm the bias allows (10 draws).
- In-hand: carry (grip gate -> standoff) 0.04 mm / <= 0.03 deg in all 10. Insert + lock 0.04-0.42 mm / 0.04-1.15 deg.
  Close -> grip gate (logged, gate 5 mm / 5 deg): 4.77-4.83 mm / 0.65-0.84 deg in ALL episodes, i.e. systematically
  just under the gate (the cap seats in the fingers on lift; includes the 1.5 mm hand lift). A reviewer should
  judge whether 5 mm is a meaningful threshold here.
- Table force during the close 3.6-5.7 N (dev5 before the grasp fix: 23-128 N). Cap-robot contact outside the fingers:
  0 N in all episodes.
- Lock: cap turn 28.7-29.9 deg for the 30 deg arm turn; lock normal force 1 s after release 0.63-1.44 N, cap motion
  < 0.002 mm; depth after release 58.4-58.7 mm.
- The phase 1 drive-torque force estimate reads 23-25 N throughout (grip-loop torques); it is logged, not used.

**Format check** (`tools/format_check.py`, all 10 vs real_team_001): FORMAT OK for all 10. Keys, dtypes and shapes of
data.npz match (extra: `cmd_q`, `cmd_grip`); phases and indices match; all meta and labels fields present, same types
(`rate_hz` 10.0); t spacing exactly 0.1 s (sim time); 1665/1665 wrist and ext JPEGs per episode, same names, 320x240
RGB, identical JPEG quantisation tables and chroma subsampling as the real files (same encoder, q90). Difference by
decision: `qpos[:,6]` is clipped to [0, 0.85] in sim, raw in real.

**Converter** (`tools/lerobot_adapter.py` -> unchanged `to_lerobot.py`, baseline variant): LeRobot `features` identical
for sim and real (state[7], action[7], wrist and ext video 240x320x3, 10 fps). insert_lock: 10 x 651 frames (real 651);
pick: 10 x 807 (real 807). The adapter only works around three converter assumptions that real_team_001 breaks too
(`labels.world`, the split from the world index, the step format).

**Sim vs real** (`joint_overlay.png`, `contact_sheet_wrist.jpg`, C7/C8 tables in `episode_table.md`):
- C8 joint distance to real per step, mean / max deg: search 0.04 / 0.9 up to carry 0.10 / 0.61 (replay); align
  2.1 / 10.8, insert 4.1 / 12.8, lock 2.7 / 8.9. The contact steps differ because the sim in-hand pose differs from the
  real one: same port, different hand pose (joint_5 about 10 deg off in the insert, joint_2 and joint_4 a few deg).
- C7 per-frame joint steps match within a few % for the replayed steps. Insert differs in shape: the sim pushes
  continuously (p95 0.075 deg/frame), the real servo inserts in small steps (p95 0.19 deg/frame). Lock: sim 1.0
  deg/frame, real 1.1-1.5.
- Wrist images (contact sheet): same views per step; tags, cap and dock line up during search, servo and align. From the
  carry on, the real blue head looks larger and closer to the camera than in the sim, the in-hand conflict above.
- Gripper: sim holds 0.64 the whole time; the real relaxes to 0.52 in the carry and re-squeezes to 0.70 for the insert
  (not modelled, phase 1 decision).

## Dev history (what changed and why)

| run | finding | fix |
|---|---|---|
| dev3 | 0 N push, sub-micron align: perfect state, insert stopped 0.3 mm short of the floor | pose-estimate bias; insert to floor contact; lock probes |
| dev4 | 193 N peak, 53 N hold: joint command wound up against the floor, force checked only at 10 Hz | push guard every physics step, command reset at contact, effort caps x0.3 |
| dev4 | 7.3 mm "carry slip" = 2.7 deg rotation of the cap about the grasp, read at the tip | gates on the grasp point plus rotation |
| dev5 | closing fingers press the cap into the table (23-128 N) | grasp raised for 2 mm fingertip clearance |
| dev5 | lock-support reading 0.6-1.8 N: normal forces only | contact test instead of a weight balance |
| dev6 | 6 of 6 pass with the new lock rule; push 9-19.5 N; table at close 3.9-5.7 N | go for rec10 |
| rec10 | images 2 frames behind qpos (annotator lag); 11 physics steps per frame | kept as `episodes_lag2_ref/`; re-recorded |
| rec10b try 1 | 3 render steps stepped physics (14 per frame); the new guard stopped the run | `world.render()`, physics-step counter |
| smoke | ffmpeg in the recorder read the tmux terminal and hung | `-nostdin`, stdin closed, timeout |
| rec10b | 10 of 10 success, lag 0, dt 0.1 s, format OK | review |

## Notes for phase 3

- Tags: the policy must not depend on the ArUco tags (owner, 12-08). Plan versions with the tags removed or randomized
  (pose, size, id, print), and an evaluation set with no tags at all.
- Randomization list from the phase 1 review still applies (light, textures, distractors, hand-eye, intrinsics, cap pose
  over the real range, in-hand offset, friction, mass, clearance, exposure, JPEG). Sample a camera delay of 0-1 frame
  explicitly (the recorder now has none).
- Batch rendering stays on GPU 2 until the GPU 1 black-render problem is solved.

## Open problems

- The in-hand pose is set by geometry, not measured (see Grasp height).
- Gripper effort 2 N m and finger friction are [ASSUMED]: at 2 N m a grasp is only marginally able to resist rotation
  (dev4: 2.7 deg slip when the cap swings horizontal). Lab measurement item, not tuned here.
- Compliance is a stand-in (effort caps, push guard). The real Kinova insert and the foam dock are softer.
- The contact force matrix has no friction (see above).
- The side camera pose is a low-confidence fit; `policy_cameras: [wrist]` stays.
- One cap start, one dock pose, replayed real joints: no variation in the approach and carry (see Scope).
- The close -> grip gate shift sits at 4.8 mm in every episode, just under its 5 mm gate.
- Insert shape: continuous push in sim vs stepwise servo in real (C7).
