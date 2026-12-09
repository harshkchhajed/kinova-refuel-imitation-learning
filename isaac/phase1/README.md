# Refuel env, Phase 1: lab replica scene (Isaac Sim 6.2)

Kinova Gen3 Lite picks cap 1 and inserts + locks it (30 deg bayonet) in dock 2 (white lock). Phase 1 is only the
scene: hardware-parity geometry, robot, cameras and lighting that render correct images and step physics stably.
Later phases (expert, recorder, randomization, batch collection) go in their own folders (phase2/, phase3/) and
copy/extend this one; nothing here depends on them.

An internal review (12-08, NO-GO -> must-fixes 1-5; not included) drove the second round.

Public copy: `out/`, `sheets/`, `real_ref/`, `env/`, `assets/cad/` and `assets/meshes/` are referenced below but
NOT included (run outputs, real frames, the team's real recording, machine details, fuel-part CAD). See the
top-level README for what you need to supply before these scripts run.

## How to run

```
cd phase1                                  # needs ISAAC_ENV and REFUEL_ASSETS, see the top-level README
tmux new -s kinova_env_p1                 # long jobs in kinova_env_* sessions
./run_all.sh                              # every version: build, physics, insertion, (v0: push), render
./run.sh build_scene.py --version v0_real          # -> out/v0_real/refuel_scene.usd + build_report.json
./run.sh physics_check.py --version v0_real        # 60 s idle + grasp-and-lift -> physics_report.json
./run.sh insertion_check.py --version v0_real      # cap vs lock contact sweep -> insertion_report_*.json
./run.sh push_check.py --version v0_real --dy_mm 0 # sim pick + arm-driven insert + lock -> push_report_dy0.json
./run.sh render_check.py --version v0_real         # 4 real moments, wrist/side/overview -> render/*.png, *.jpg
GPU=2 ./run.sh ...                                 # RTX 3090: renders only, when no factory_* job uses it
LOG=out/x/y.log ./run.sh ...                       # every run logs to its own file (default out/<script>_<args>.log)
bash tools/run_diag.sh; bash tools/run_diag_final.sh   # arm drive diagnostics -> out/v0_real/drive_diag.jsonl
bash tools/freeze_env.sh                           # env/ (pip freeze, conda list, system, asset md5)
```

GPU: `run.sh` defaults to `GPU=1` (RTX PRO 6000, free while no GUI stream runs on it);
`GPU=2` = RTX 3090, the fallback, and the only allowed choice whenever a GUI runs on GPU 1. On a single-GPU
machine use `GPU=0`.
`common.start_app` refuses anything but `CUDA_VISIBLE_DEVICES` 0, 1 or 2. The RTX renderer enumerates all three GPUs
through Vulkan in PCI order (0 = 2080 Ti, 1 = PRO 6000, 2 = 3090) and only takes the one with a visible CUDA
device, so `active_gpu` = the PCI index and `physics_gpu` = 0. Checked with `nvidia-smi` for both GPUs.
CPUs 1-15,17-31 (0 and 16 stay idle). Render mode `PathTracing` (the default RealTimePathTracing renders black).
Physics: CPU PhysX, TGS, 120 Hz, 32 position / 1 velocity iterations (GPU dynamics broke the grasp, see below).

Every report carries `cfg_sha256` (sha256 of the merged config) and every script takes `--seed` (unused in Phase 1,
plumbed for Phase 2). `tools/freeze_env.sh` freezes the software into `env/`: `env6_pip_freeze.txt`,
`env6_conda_explicit.txt`, `system.txt`, `assets_md5.txt` (not included here). The Gen3 Lite USD came from "URDF USD Converter v0.3.2" (usda header; the pip
package `urdf-usd-converter==0.3.2` is in env6). The exact conversion command was not recorded when the asset was
made, so `assets_md5.txt` pins the files.

Offline tools (`tools/`, python3 + OpenCV 4.5, no Isaac; the fits need the real frames, set `REAL_EPISODE`): `fk.py` URDF FK; `fit_wrist_cam.py` wrist camera fit;
`fit_ext_cam.py` side camera fit; `fit_inhand.py` in-hand cap pose from real frames; `prep_meshes.py` weld/refine
CAD; `export_colliders.py` (plain python) + `bore_sections.py`, `bore_overlap_sheet.py`,
`cap_lock_overlap.py` collider pictures and exact overlap; `compare_tags.py`, `make_sheets.py` real-vs-sim.

## Files

| file | what |
|---|---|
| `scene_cfg.yaml` | every v0_real parameter with provenance: [TEAM] [REAL] [CAD] [FIT] [URDF] [ASSUMED] |
| `versions/v*.yaml` | overrides deep-merged onto scene_cfg.yaml (dicts merge, lists/scalars replace) |
| `build_scene.py` | builds `out/<v>/refuel_scene.usd` |
| `physics_check.py` | idle 60 s; grasp at the real grasp joints; lift 5 cm |
| `insertion_check.py` | cap on a compliant D6 "hand" pushed into the lock at 3 mm/s: offsets, tilts, +-30 deg twist |
| `push_check.py` | sim pick with the real joint angles, IK insert on the port axis by the ARM, stall gate, lock turn |
| `drive_diag.py` | arm static error per variant (gravity, iterations, Hz, gains, armature, effort caps) |
| `render_check.py` | real moments; held cap at the fitted in-hand pose; recorder-identical 320x240 JPEG q90 |
| `common.py`, `fk.py` | guarded app start, cfg merge + hash + seed, camera maths, in-hand pose, penetration check |
| `assets/` | ArUco ids 0-4, wood/tile textures; `meshes/` (welded caps, welded+refined locks) and `cad/` raw copies are not included |
| `real_ref/` | real_team_001 `data.npz`, `meta.json` (the team's real run; not included) |
| `sheets/` | comparison sheets (see Results; not included, most contain real frames) |

## Scene (v0_real), as settled after the review

- Robot: `gen3_lite_2f.usda` by reference (variant `physx`). Arm drives 300 N m/deg, damping 5 (about 2-3x critical), URDF effort caps
  (10/14/10/7/7/7 N m), armature 0.1 on every arm joint, robot links without gravity (= the Kinova controller's
  gravity compensation). `end_effector_link` gets 0.01 kg (no inertial in the URDF).
- Gripper: one driven joint `right_finger_bottom_joint`, 20 N m/deg, 2 N m cap [ASSUMED]. URDF mimics as
  `PhysxMimicJointAPI:rotZ`. Finger friction 1.0/0.9; finger colliders stay instanced (de-instancing them to set
  contact offsets broke finger contact: fingers closed through the cap).
- Cap 1: welded CAD (`assets/meshes/cap_1_weld.obj`, closed manifold), SDF collider (res 512), 0.1 kg,
  friction 0.35/0.30, offsets 2 mm / 0. A refined (<= 3 mm) cap mesh made the grasp fail 4 of 4 times: dropped.
- Lock 2: welded + refined (<= 2 mm, 178k triangles) CAD, **static SDF** collider (res 512), friction 0.35/0.30,
  offsets 2 mm / 0. Placed with the entry-face centre on the port entry [0.647, -0.161, 0.344], bore axis -x,
  keyway up. Rotation bug fixed: the first build stacked the axis list as rows (bore along +y).
- Lock entry: the CAD is not sharp: 2.6 mm fillet (bore r 32.4 at 2.5 mm depth -> r 34.9-35.1 at the face). The
  stated 44 mm-radius lead-in is NOT in the STL (outer wall r 37.6): not modelled; measure.
- Wrist camera: hand-eye 12-05 + RealSense optical convention + fitted correction rotation (-2.0, -0.33, 0) deg in
  the optical frame, fx = fy = 395.0 at 640x480, centred principal point. Saved like the real recorder:
  BGR, `cv2.resize` INTER_LINEAR to 320x240, JPEG q90 (`render/<moment>_wrist.jpg`).
- Side camera: unchanged fit, LOW confidence. Not for the first policy (`dataset.policy_cameras: [wrist]`).
- Buzzer (tag 0) now in v0; table has a light wood-grain texture.

## Results (12-08, review must-fixes)

### 1. Cap-lock contact pair (insertion_check.py; sheets/bore_sections.png, sheets/bore_contact_before_after.png)

Meshes: lock_2.obj 2412 vertices / 804 faces -> 404 welded vertices, every edge shared by exactly 2 faces; cap_1.obj
864 -> 148. Bore centre of the built collider = port entry within 0.07 mm at 1-58 mm depth (circle fits).

Test: cap (dynamic, gravity off) on a compliant D6 "hand" (lateral 1500 N/m, axial 3000 N/m, 30 N cap, tilt
0.05 N m/deg, twist 0.2 N m/deg [ASSUMED]) pushed along the port axis at 3 mm/s from 5 mm out to 70 mm; stall gate
like the team's (1 s window, progress < 0.25 x command) active from 3 mm before the entry. All colliders on (box,
panel, table, lock) since the re-check. SDF actually active: the cap enters 60 mm with its side arm; a convex hull of
the cap stops at 24 mm.

| start offset | outcome | depth mm | tip off-axis at end mm | max push N | cap-in-wall mm |
|---|---|---|---|---|---|
| 0 | FULL (floor) | 60.0 | 0.02 | 6.9 | 0 |
| +-1 / +-2 mm | FULL | 60.0 | 1.0 / 2.0 | 6.9 | 0 |
| +-3 mm | FULL | 60.0 | 2.3 / 2.4 | 7.1 | 0-0.07 |
| +-5 mm | FULL (fillet capture) | 60.0 | 2.4 | 7.8 | 0.2 |
| +-7 mm | JAM at the face | 0.4-0.5 | 6.9 | 7.0 | 0 |
| +-10 mm | JAM at the face | 0.15-0.2 | 9.7-9.9 | 6.9 | 0 |
| tilt +-1 / +-2 deg | FULL | 60.0 | 0.1-0.2 | 6.9-8.0 | 0 |
| tilt +-4 deg | FULL | 60.0 | 0.3-0.5 | 11.4 | 0.8 |
| twist after the floor | +30 deg: turns 29.8 (groove); -30 deg: blocked at -7.6 (keyway wall, lug play) | | | | |

The asymmetry the coordinator flagged (+5/+7/+10 JAM at 42 mm, -5/-7/-10 FULL) had two causes, both fixed:
(a) the stall gate only armed once the cap was 3 mm INSIDE, so a cap stuck on the face kept being pushed and the
soft hand tilted it in (-10 mm: stuck at 0.1-0.7 mm while the command ran to 7 mm, tilt 7.7 deg, then slid in);
(b) the lock as a static triangle mesh against the SDF cap gave one-sided contact: at +5 mm the cap went 1.9 mm into
the +y wall (exact CAD overlap test, `tools/cap_lock_overlap.py`), jammed at 42 mm, and the -30 deg twist passed
through the keyway wall. With the gate fixed and the lock as a static SDF the sweep is symmetric (table above).
Raw before/after runs: `out/v0_real/evidence/`.

Arm-driven insert (push_check.py, ALL colliders on: sim pick at the real joint angles, lift 5 s, carry 10 s through
the real grasp-home waypoint (frame 850), straight IK line on the port axis at 3 mm/s, gripper command held). Logs:
`out/v0_real/logs/push_dy{0,6,10}.log`, reports `push_report_dy{0,6,10}.json`.

| line offset | result | push force (mean last 1 s / peak) | in-hand slip |
|---|---|---|---|
| 0 mm | tip 59.5 mm (floor), 0.11 mm off axis; joint_6 +30 deg turns the cap 27.1 deg | 42.2 / 98 N | 4.7 mm |
| 6 mm | JAM at the face (0.5 mm), stall gate at 17.7 s | 58.6 / 81 N | 5.9 mm |
| 10 mm | JAM at the face (0.1 mm), stall gate at 17.6 s | 59.4 / 93 N | 6.5 mm |

Before the box fix and the waypoint, the direct 775 -> 900 carry swept the hanging cap through the box once its
colliders were on: the cap was knocked 14-27 mm in the hand (damping trials 5/10/15/30 all showed it,
`out/v0_real/evidence/damping_trials/`), and with that skewed grasp a 6 mm line offset still "seated". With the
real waypoint the sim grasp stays 2.5 mm / 1.2 deg from nominal and 6 mm jams, as the geometry says it should
(2.6 mm fillet capture + 2.3 mm clearance). The push forces (42-59 N) are high for the real arm (no gravity load on
gravity-free links, rigid dock): Phase 2 must reject episodes above 25 N (review condition C3).

Side arm vs box (corrected after the re-check): with the lug up the keyway the cap's side arm hangs DOWN to 63.5 mm
below the cap axis (23.5 mm below the lock foot) and, at full depth, sweeps 15-65 mm in front of the entry face.
The real robot does the same: at frame 1075 the wrist image is rolled (image right = world +z), so the arm at
image-left hangs down. The first README misread it as horizontal. The cap and keyway orientation were right; the
[ASSUMED] box was wrong (front edge 47 mm in front of the face, so the arm hit its top). The box front edge is now
at the entry-face plane and every test runs with all colliders on.

### 2. Arm drive model (drive_diag.py, out/v0_real/drive_diag.jsonl; 4 moments, 2 s hold, max over joints)

| variant | static error deg | tool error mm |
|---|---|---|
| old base (5000/500 per deg, 5x effort, 120 Hz, 32 iterations) | 0.122 | 1.41 |
| + 0.1 kg payload | 0.129 | 1.52 |
| gravity off | 0.000 | 0.000 |
| 64 / 128 position iterations | 0.061 / 0.030 | 0.70 / 0.35 |
| 240 Hz | 0.062 | 0.71 |
| stiffness 1000 / 300 / 100 | 0.122 / 0.139 / 0.194 | 1.45 / 1.59 / 2.03 |
| armature 0.1 / 0.5 (k 300) | 0.030 / 0.027 | 0.27 / 0.25 |
| URDF effort caps (1x) | 0.122 | 1.41 |
| mimic off | 0.122 | 1.41 |
| as built, damping 30 (first re-check) | 0.000 | 0.000 |
| **as built, damping 5** (gravity-free links, 1x caps, k 300, armature 0.1) | **0.000** | **0.000** |

Cause: solver non-convergence under the gravity load (the error halves with 2x iterations or 2x rate and does not
move with stiffness; joint_1 is vertical and still had 0.13 deg). With the cap gripped and lifted (physics_check):
damping 30 gave 0.078 deg (joint_3) and 0.61 mm tool error; damping 5 (re-check should-fix) gives 0.014 deg and
0.12 mm, inside the 0.02 deg / 0.3 mm gate, and the close now moves the cap 0.72 mm instead of 3.2 mm. The 0.1 kg
`final_payload` rows of the first round were meaningless (payload on a gravity-free link) and were dropped.

### 3. Held cap and gripper channel (tools/fit_inhand.py, sheets/inhand_fit_*.png; push_check.py)

Blue-head silhouette fit (CAD head + tag-paper occluder, fitted camera) on real frames 1075/1300/1560:

| in-hand pose | IoU with the real blue head | tip at the real locked joints |
|---|---|---|
| nominal (FK at grasp frame 740 + table pose) | 0.31 | 5.7 mm off axis, 55 mm deep |
| free fit | 0.93 | 15.6 mm off axis, 38 mm deep (impossible) |
| fit constrained to the port (render_check 'held') | 0.61 | 0.3 mm off axis, 58.7 mm deep |
| **physically grasped in sim** (push_check pick, dy 0) | **0.32** (f1075 0.318, f1300 0.315, f1560 0.319) | 4.3 mm off axis, 57.1 mm deep |

The image wants the cap ~16 mm nearer the camera than FK + port + CAD allow. Equivalent: a port entry 21.7 mm nearer
the robot, or a bigger real head, or a hand-eye range error. To measure: photo of cap 1 in the closed gripper with a
ruler, and the port-to-panel distance. Render check at the locked moment: cap 0.36 mm into the lock (CAD test).

The sim pick produces the NOMINAL pose (2.5 mm / 1.2 deg from it), so Phase 2 demos would look like IoU 0.32, not
0.61 (`sheets/inhand_score_sim_grasp.png`: red nominal, green sim grasp). Phase 2 must therefore sample the in-hand
pose per episode through the pick itself: `cap.in_hand.phase2_range_capframe_mm` = 0-16 mm toward the palm (cap +z)
and 0-16 mm along the pad (cap -y), nominal to free fit, realised as a grasp offset at the pre-grasp (deeper along
the approach, shifted along the pad width), with the realised cap-in-hand pose logged per episode. The offset keys
are now named `offset_capframe_*`: the code always applied them in the cap frame (first round mislabelled them ee).

Gripper trace, sim vs real: close 0.646 vs 0.636; carry 0.645 vs 0.52; insert 0.643-0.647 vs 0.69-0.71 (empty
close 0.707). The sim does not model the real relax and re-squeeze. Decision (`dataset` in scene_cfg.yaml):
ACTION = binary command (0 open / 1 close toward 0.80, stall on contact); OBSERVATION = measured
`right_finger_bottom_joint` clipped to [0, 0.85] plus the binary command.

### 4. Wrist camera (tools/fit_wrist_cam.py, compare_tags.py on the recorder-identical JPEGs)

| model (211 corner sets) | parameters | median px |
|---|---|---|
| centred principal point | f 206.6 | 6.7 |
| free principal point | f 198.5, cx 161.3, cy 112.7 | 2.9 |
| centred + optical rotation (used) | f 197.5, rx -2.0 deg, ry -0.33 deg | 2.9 |

Chosen: the rotation, read as hand-eye error (the 12-05 calibration spread was 4-7 mm, which allows ~2 deg; a
RealSense factory principal point 14 px off centre at 640 would be unusual). camera_info will settle it.
Tag offsets real vs sim (320x240): pre-grasp tag 1 7.2 px (was 15.8), standoff tag 2 2.5 px (was 5.6), locked
tag 2 2.7 px (was 6.8); size ratio 0.99-1.02. The cap tag alone prefers f 188 (dock tag 202): its print or range.

### 5. Reproducibility

`env/` freeze, `cfg_sha256` + `--seed` in every report,
physics + insertion (axis) on every version:

| version | idle drift mm | idle arm err deg | grasp stall | cap moved by close mm | lift rise / slip mm | lift arm err deg / tool mm | insertion axis | twist +30 / -30 deg |
|---|---|---|---|---|---|---|---|---|
| v0_real | 0.0006 | 0.000 | 0.645 | 0.72 | 50.1 / -0.04 | 0.014 / 0.12 | FULL 60.0 | 29.8 / -7.6 |
| v1, v2, v5, v6 | same as v0 | | | | | | | |
| v3_dock_pose | 0.0006 | 0.000 | 0.645 | 0.72 | 50.1 / -0.04 | 0.014 / 0.12 | FULL 60.0 | 29.7 / -7.6 |
| v4_cap3_dock4 | 0.0002 | 0.000 | 0.472 | 2.99 | 49.8 / 0.09 | 0.012 / 0.12 | FULL 60.0 | 29.6 / -6.0 |

### Rendering on the RTX PRO 6000 (OPEN)

Every render on GPU 1 is pure black (mean RGB 0.0), whatever we tried: `CUDA_VISIBLE_DEVICES=1` with active_gpu 1;
`0,1` with active 1 / physics 1; no `CUDA_VISIBLE_DEVICES` with activeGpu 1 / cudaDevice 1 (the GUI
settings); PathTracing with and without the OptiX denoiser, RaytracedLighting, RealTimePathTracing; the
`isaacsim.exp.full.kit` experience; 8 extra `world.render()` calls before the capture. The renderer reports the
6000 active, but the annotator never gets a frame ("SdRenderVarPtr missing valid input renderVar LdrColorSDhost").
Re-check probe (`tools/probe_gpu1_readback.py`, log `out/probe_gpu1/probe.log`, result `out/probe_gpu1/probe.json`):
the same side-camera frame read three ways on GPU 1, (a) the host `rgb` annotator, (b) `get_annotator('rgb',
device='cuda')` read back to numpy, (c) `capture_viewport_to_file`: all three are pure black (mean 0.0), and the
Kit log has no `[Error]` line. Since even the viewport capture is black, the frame itself is empty, not the host
readback. (The `LdrColorSDhost` warning also appears on the working 3090, so it is not the cause.) Physics on GPU 1
is fine. The renders in `out/*/render` were made on the 3090 (`tools/render_gpu2.sh`, one process, only while no
factory job used it). Phase 3 batch rendering on the 6000 still needs a fix; next idea: a GUI-style run of the
streaming experience with a virtual viewport, since the GUI stream did show path-traced frames on that card.

### Sheets (not included in the public copy)

- `<moment>_real_vs_sim.png`: real | v0, wrist + side (moments: search f10, pregrasp f680, standoff f1075,
  locked f1560)
- `<moment>_all_versions.png`: real | v0 | v1..v6, rows wrist / side / overview
- `bore_sections.png`: lock collider sections at 1-58 mm with the +5 / -10 mm cap starts
- `bore_contact_before_after.png`: +5 mm end pose, lock trimesh (cap 1.9 mm in the wall) vs lock SDF
- `inhand_fit_*.png`: real wrist frames with the nominal (red) and fitted (green) head silhouettes
- `inhand_score_sim_grasp.png` / `.json`: nominal (red) vs the physically grasped sim cap (green), IoU 0.32
- `out/v0_real/render_inhand_sim/`: v0 wrist/side renders with the physically grasped cap (standoff, locked;
  kinematic placement at the real locked joints puts it 1.44 mm into the lock, 0.36 mm for the fitted pose)
- `held_cap_real_vs_fit_vs_simpick.png`: real | fitted held pose | physically picked cap, standoff and locked
- Phase 2 conditions C1-C10 come from the internal re-check review (not included): colliders on, closed-loop expert, reject > 25 N,
  success on the cap, measured qpos at 10 Hz by sim time, binary gripper, real phase speeds, IK on the real branch,
  recorder-identical JPEGs, per-episode cfg hash / seed / in-hand pose / force / slip

## Versions

| version | what changes vs v0_real |
|---|---|
| v0_real (default) | lab replica (this README) |
| v1_lighting | dim warm dome (250), low warm distant key from the robot's right: hard shadows |
| v2_materials | dark textured wood table, tiled floor, blue-grey walls, blue box, grey panel, black cabinet |
| v3_dock_pose | port entry (0.62, -0.23, 0.344), dock yaw -15 deg, smaller box (real joints no longer line up, on purpose) |
| v4_cap3_dock4 | cap_3 + lock_4 (yellow, bore r 42.3), tags 3 and 4, cap 0.186 kg; port and layout [ASSUMED]; PARKED (no real cap-3 episode) |
| v5_clutter | cap 3 lying on its side, three boxes (buzzer now in v0 too) |
| v6_camera_noise | hand-eye +3 mm / (1, -1, 1) deg on top of the fitted correction; side camera ~5 cm / 3 deg |

These are fixed variants that prove the override mechanism, not randomization. Phase 3 should sample ranges per
episode (review: light, textures, distractors, hand-eye >= 2 deg / 10 mm, fx 5 %, cy 8 px, cap pose over the real
range r 0.34-0.44 m / bearing -45..+15 deg, in-hand offset, friction 0.2-0.8, mass, clearance, exposure, JPEG).

## ASSUMED values to measure on the real setup
1. Wrist `camera_info` at 640x480 (fx 395.0 and the 2 deg correction are fits); both tag prints with calipers.
2. Cap 1 in the closed gripper (photo + ruler): in-hand pose; port-to-panel distance (the 16-22 mm conflict).
3. Keyway direction vs the cap side arm, and the box front edge (side-arm collision).
4. Lock entry: the 44 mm lead-in (not in the STL; the STL has a 2.6 mm fillet).
5. Side webcam pose and intrinsics.
6. Cap mass, PLA and pad friction, gripper force (2 N m), dock box and panel sizes, floor height, lighting.
7. Cap tag orientation vs the lug (tag x = mesh +y), buzzer tag size and yaw.
8. v4: dock 4 port, lock 4 keyway, cap 3 colours and mass.

## Open items
- GPU 1 renders black (above).
- Push forces 42-59 N on a rigid dock with gravity-free links: Phase 2 rejects > 25 N (C3); dock compliance open.
- Left finger lags 0.04 rad under load (mimic compliance). Finger friction binding on instanced colliders unverified.
- Real gripper relax/re-squeeze not modelled (binary action decided).
- Dock compliance (foam box) not modelled: the lock is static.
- Real-time factor: headless steps run faster than real time; time Phase 2 recording by sim time.

