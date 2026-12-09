# Isaac Sim playbook (multi-GPU server, Kinova refuel project)

A working notebook: what we run, the settings that work, and the traps we hit. Every entry was tested on
the multi-GPU server described below unless it says otherwise. Started 2026-12-08, Isaac Sim 6.2. Add to it as you go; date new lessons.

Server-side helper scripts named here (`install6.sh`, `run_stream6.sh`, `lesson1_scene.py`) are not part of this repo.

## 1. Machine and layout

- A shared multi-GPU Linux server, reached over SSH.
- A multi-GPU server (one card renders headless, one doesn't). GPUs in nvidia-smi / CUDA PCI order: 0, 1 (does not
  render headless) and 2 (renders).
  Driver 595, CUDA 13.2. No sudo, no docker.
- Work only inside the project folder (`$PROJECT_ROOT` below). Keep CPUs 0 and 16 idle (pin with `taskset -c 1-15,17-31`).
- Remote shell is dash: no `{a,b}` brace expansion in ssh one-liners. Never `pkill -f` / `pgrep -f` a pattern
  that also appears in your own ssh command line (it kills your shell). Use `tmux kill-session` or exact PIDs.
- Long jobs run in tmux sessions named `kinova_*` so they survive a dropped connection.

```
$PROJECT_ROOT/isaac/
  env6/                 Isaac Sim 6.2 venv (python 3.12), the one we use
  env/                  Isaac Sim 5.1, unused (crashes on driver 595), safe to delete (17 GB)
  assets/gen3_lite/     URDF + meshes, converted USD gen3_lite_2f/gen3_lite_2f.usda ($REFUEL_ASSETS/gen3_lite)
  assets/fuel_parts/    cap_*.obj, lock_*.obj (units: mm; not public)
  run_stream6.sh        GUI over WebRTC
  lesson1_scene.py      first scripted scene (robot + cap + lock + drives), tested
  refuel_env/phase1/    lab replica scene, 7 versions (v0_real .. v6_camera_noise)
  refuel_env/phase2/    scripted expert + recorder
  refuel_env/phase3/    randomized segment demos for the hybrid policy
```

## 2. Install (done once, for reference)

- pip install of Isaac Sim 6.2 into a python 3.12 venv (`install6.sh`, log `install6.log`). NVIDIA's pip index.
  The EULA is accepted by `OMNI_KIT_ACCEPT_EULA=YES` in every launcher.
- First start compiles shaders for several minutes. Later starts reuse the cache (~1 min).
- Why not 5.1: it crashes in `librtx.scenedb` on driver 595. 6.2 is fine.

## 3. GPU rules (the ones that cost us time)

1. **Pin the GPU with CUDA, then pick it again for the renderer by its Vulkan index.**
   The RTX renderer sees all three GPUs through Vulkan (0, 1, 2) but only accepts the one
   CUDA can also see. With `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` the working pair is
   `active_gpu=2` (renderer, Vulkan index) + `physics_gpu=0` (CUDA index inside the visible set).
   `active_gpu=0` there picks GPU 0 and fails with "No device could be created".
2. **One Isaac process per GPU when a GUI is open.** A headless job started on the GPU running the streamed GUI
   killed the GUI with `ERROR_DEVICE_LOST`. GUI closed = GPU 1 is free for jobs.
3. **Jobs:** physics on GPU 1. Headless RENDERING on GPU 1 is black (open, see lessons): render
   on GPU 2, coordinated with the factory session.
4. Check what you are on: `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv`.

## 4. Rendering

- **Use Path Tracing.** "RTX - Real-Time 2.0" (`RealTimePathTracing`, the 6.2 default) renders a black viewport
  and black camera frames on this server (IOMMU on, 3 GPUs). Set `--/rtx/rendermode=PathTracing`
  (GUI launcher) or the same setting in scripts.
- Phase 1 settings that give clean frames: 16 spp per frame, 40 warm-up frames, OptiX denoiser.
- Dataset images must match the real recorder: 320x240, `cv2.INTER_LINEAR` resize, JPEG quality 90.

## 5. GUI over WebRTC

- Server: `run_stream6.sh` (tmux `kinova_isaac_stream`, GPU 1, 1920x1080, 30 fps, Path Tracing).
  Ports 49100/tcp (signal) and 47998/udp (media).
- Client: NVIDIA's Isaac Sim WebRTC Streaming Client, pointed at the server address. (The .deb can be unpacked
  without sudo.)
- Picture quality is limited by the remote link (~26 Mbit/s). Fine for learning the UI, not for judging image quality:
  judge renders from saved PNGs.
- Stop it when done (frees GPU 1): `tmux kill-session -t kinova_isaac_stream`.

## 6. GUI basics that tripped us

- **Add the robot by reference**, not File > Import: importing the URDF replaces the whole stage (ground, light
  and everything else vanish). Create an Xform, Add > Reference to `gen3_lite_2f.usda`.
- Choose the variant **Physics = physx** on the robot prim.
- The converted joints have **drive stiffness 0**: the arm falls limp. Set each joint drive to stiffness 1000,
  damping 100 (tested: joint_2 target 30 deg reaches 30.4 deg).
- Articulation root: `/World/gen3_lite/Geometry/world/base_link`.
- OBJ parts are in mm: scale 0.001.
- Black screen after clicking a prim = render mode (section 4), not a missing light.

## 7. Physics settings that work (phase 1, v0_real)

- 120 Hz, TGS solver, CPU PhysX.
- Cap: SDF triangle-mesh collider (resolution 256) on the dynamic body. A convex decomposition bloats the 2.3 mm
  bore clearance and the 10 mm keyway lug.
- Lock: static triangle mesh (exact concave bore, keyway and floor; PhysX allows concave meshes on static bodies).
- `end_effector_link` has no inertial in the URDF: give it 0.01 kg or PhysX warns about negative mass.
- Gripper: one driven joint `right_finger_bottom_joint` (0 open .. 0.85), mimics as PhysX mimic constraints.
  Real reference: holding cap 1 peaks ~0.57-0.66, empty close 0.707.
- Verified numbers: idle drift 0.0007 mm over 60 s, lift slip 0.19 mm, gripper stall 0.646 on cap 1.

## 7b. ROS 2 bridge without system ROS (factory session, 12-08, tested)

- Before python starts:
  `export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`
  and append `.../isaacsim/exts/isaacsim.ros2.core/jazzy/lib` to `LD_LIBRARY_PATH`. Then enable the
  `isaacsim.ros2.bridge` extension.
- A plain env6 python can import the bundled rclpy through `sys.path` (`.../isaacsim.ros2.core/jazzy/rclpy`).
- ROS_DOMAIN_ID: the factory session uses 57. Pick a different one for other ROS work on the server.
- 6.2 change: `ROS2PublishJointState` no longer reads the robot itself. Feed it from
  `isaacsim.sensors.physics.IsaacReadJointState`.
- Headless `world.step(render=True)` ran at ~1.9x real time. Anything that times a handshake must use `/clock`
  (sim time), not wall time.
- Extra pip packages without touching env6: `pip install --no-deps --target <dir> pkg==ver`, then add `<dir>` to
  `sys.path` (example: `asyncua==2.2.0` in `factory/pylib_env6`; its deps are already in env6).

## 7c. Action graphs, conveyor, OPC UA (factory session, 12-08, tested)

- Action graphs (conveyor node, ROS 2 nodes, anything on OnPlaybackTick) are evaluated only on app updates.
  `world.step(render=False)` never runs them. After changing a graph input, do one `render=True` step
  (measured: a belt start waited 2.5 s for the next rendered frame).
- Conveyor in 6.2: `isaacsim.asset.gen.conveyor.create_conveyor_belt(stage, prim)` on a kinematic rigid body.
  Direction = node input `inputs:direction`. Speed = graph variable `Velocity`. Set it at runtime with
  `og.get_graph_by_path(p).find_variable('Velocity').set(g.get_default_graph_context(), v)`.
  The USD attribute is read only at load.
- Never give a conveyor body a scale op. A `Cube` (size 1) with `xformOp:scale (2.4, 0.4, 0.05)` moved the pallet at
  scale_x times the commanded speed after more than one `world.reset()` (0.24 m/s for 0.1), while the authored
  surfaceVelocity still read 0.1. Use an unscaled box Mesh with real vertices (convexHull, kinematic). Guard every run:
  fail if cruise speed is off by more than 2 % (factory `cell_scene/debug_speed.py`).
- A loose part on a pallet slides about v^2/(2 mu g) at a hard stop (13 mm at 0.4 m/s). Matters if the cap ever
  rides unlocked.
- Bundled Humble works too: `.../isaacsim.ros2.core/humble/lib` + its rclpy (built for py3.12), with
  `ROS_LOCALHOST_ONLY=1` (Humble's switch).
- asyncua: the server caps the session timeout at 600 s (harmless warning). Notify latency is about the publishing
  interval (10 ms); reads take 0.3-0.5 ms.

## 7d. Contact, drives and tensor API (refuel phase 1, 12-08, tested)

- Tight insertions: make BOTH parts SDF colliders (resolution 512; the static lock too). An SDF dynamic part against
  a static triangle mesh gave one-sided contact (1.9 mm into one wall, a twist passed through the keyway wall).
- Keep the dynamic part's SDF on the welded CAD mesh. Refining it into thin triangles broke grasping (4/4 failed).
- Stall gates: arm them from first contact, not after some insertion depth, or a soft hand wiggles a jammed part in.
- YAML axis lists: `np.array([ax, ay, az])` stacks ROWS. Transpose, and assert one known axis.
- Arm static error under gravity is solver non-convergence, not drive softness (it halves with 2x iterations or
  2x rate; stiffness does nothing). Settled: gravity off on robot links (stands in for Kinova gravity comp),
  URDF effort caps 1x, stiffness 300 / damping 30 per deg, armature 0.1 -> 0.000 deg without load. With a gripped
  part it is still 0.03-0.08 deg.
- PhysX GPU dynamics broke the gripper grasp. Stay on CPU TGS, 120 Hz, 32 position / 1 velocity iterations.
- Converted Gen3 Lite USD: finger colliders are instanced (de-instancing broke finger contact). Visual prims reuse
  link names: find links by `RigidBodyAPI`, not by name.
- Read link poses with `art._articulation_view._physics_view.get_link_transforms()`. `SingleXFormPrim` on links
  edits xform ops and invalidates the view. Create render products before `world.reset()`.
  `SingleRigidPrim.get_linear_velocity` gave nonsense, and so does the plural
  `RigidPrim.get_linear_velocities()` (2.4x too high on a conveyor pallet, factory 12-08): use finite differences of the pose.
- Real-recorder image match: BGR, `cv2.resize(..., INTER_LINEAR)` to 320x240, JPEG quality 90.
- Server habits: `tmux has-session -t name` matches prefixes, use `-t =name`. `cp` on the NFS project share hung twice;
  use rsync or symlinks. Tool waits longer than ~3 min get backgrounded: poll instead.

## 8. How we build environments

- One folder per phase, each runnable on its own. Later phases copy and extend; they never edit earlier ones.
- One `scene_cfg.yaml` with every parameter tagged by where it came from: [TEAM] [REAL] [CAD] [FIT] [ASSUMED].
  `versions/*.yaml` override it (dicts merge, lists and scalars replace).
- Every phase ships three checks: build, render (compare sim vs real frames side by side), physics (numbers in
  a JSON report). Sheets of real | sim images are the fastest review tool.
- Review gate: an independent review after every important step; fix, then move on.
- Compare against real data, not against intuition: joint angles and frames from a real episode
  (`real_ref/`), ArUco tag offsets in pixels, gripper values from the real bag.

## 9. Lessons log

- 12-08: Isaac 5.1 crashes on driver 595, use 6.2.
- 12-08: Real-Time 2.0 = black frames here, use Path Tracing.
- 12-08: never share a GPU with the streamed GUI (ERROR_DEVICE_LOST).
- 12-08: `CUDA_VISIBLE_DEVICES=N` needs `active_gpu=N` (Vulkan index) and `physics_gpu=0`.
- 12-08: URDF import replaces the stage; add by reference.
- 12-08: converted drives have stiffness 0.
- 12-08: arm static error 0.12-0.30 deg did not shrink with 5x stiffness: a drive-model issue, not gains
  (open, being fixed in phase 1 must-fix 2). At 0.13 deg the tool is ~2.5 mm off, larger than the 2.3 mm bore
  clearance.
- 12-08: insertion sweep gave JAM at +5/+7/+10 mm but FULL at -5/-7/-10 mm: physically impossible, so a collider
  or test-axis bug (under investigation).
- 12-08: the insertion asymmetry was a test/collider bug. After the fix, 0 to +-5 mm seat and +-7/+-10 mm jam on both sides.
- 12-08: headless renders on GPU 1 are fully black (mean RGB 0; log: `missing valid input renderVar
  LdrColorSDhost`) with every setting tried: CUDA_VISIBLE_DEVICES=1 / 0,1 / unset, all render modes, the full
  experience kit, extra pre-capture renders. Physics on GPU 1 is fine. Renders run on GPU 2 for now (open).
- 12-08 (factory): ROS 2 bridge, asyncua and headless sim-time lessons, see section 7b.
- 12-08 (factory): PLC-style handshakes need a command id echoed back with Done; without it, an arm that finishes
  after a fault/reset completes the wrong command.
- 12-08 (factory): on reset, never restart a cycle on the pallet in the cell: release it with route FAULT.
- 12-08 (factory): with a scaled clock, scan period / time_scale must stay <= 1/4 of the smallest timeout.
- 12-08 (factory): `tmux kill-session` does not reliably stop a job started via `timeout ... python` (the python child is reparented to init and holds the GPU ~30 s). Check nvidia-smi and kill exact PIDs.
- 12-08 (phase 1 probe): GPU 1 renders stay black through all three readback paths (host annotator,
  `get_annotator('rgb', device='cuda')`, `capture_viewport_to_file`). Record images on GPU 2.
- 12-08 (phase 2): a one-shot `nvidia-smi` free check is not enough when another job chains short runs: require the
  GPU free on 3 checks 20 s apart before starting.
- 12-08 (phase 2): `world.reset()` rebuilds the simulation view: re-`initialize()` every prim and contact view after it.
- 12-08 (phase 2): drive-torque "push force" is dominated by grip-loop torques (104 N at 0 mm offset). Gate on
  contact forces (contact force matrix on the cap) instead.
- 12-08 (phase 2): `to_lerobot.py` does not accept real ep_record labels as they are (needs labels.world, reads
  steps[i][2] as a dict). Use `phase2/tools/lerobot_adapter.py`.
- 12-08 (factory): the Gen3 Lite USD with Physics = none still carries 11 convexHull colliders (from
  payloads/instances.usda). Assert zero colliders with `Usd.PrimRange(..., Usd.TraverseInstanceProxies())`, or leave
  it out of physics runs.
- 12-08 (factory): PhysX sleep freezes bodies and makes "no drift" checks vacuous (bit-identical poses). Set
  `PhysxRigidBodyAPI` sleepThreshold 0 on anything you measure, and log every physics step for peaks (20 Hz sampling
  missed tilt peaks).
- 12-08 (factory): pallet creep on a running belt is stick-slip: judge rest over 1 s windows, not single-step speeds.
- 12-08 (phase 1): with all colliders on, a direct joint-line carry swept the hanging cap through the dock box and
  knocked it 14-27 mm in the hand, with no warning in the logs. Route expert paths through the real waypoints.
- 12-08 (phase 1): judge pose matches on a physically grasped object, not a kinematic placement (fitted pose IoU 0.61,
  real sim pick 0.32).
- 12-08 (phase 1): arm damping near 10x critical left 0.6 mm loaded error and a 3 mm cap shift on close; damping
  5 N·m·s/deg (stiffness 300) gives 0.12 mm and 0.72 mm.
- 12-08 (phase 1): wrist images can be rolled: check world axes with FK + hand-eye before reading "up" from an image.
- 12-08 (phase 1): replace running scripts with `mv`, not in-place edits; add `.nfs*` to `.gitignore`.
- 12-08 (phase 1/2): a stiff position-driven arm pushing a gripped part into a rigid SDF lock stores large spring
  forces (42 N mean, 98-193 N peaks) and slips the part 4-7 mm in the hand. Insertions need compliance or target
  back-off at contact (under investigation).
- 12-08 (phase 2): the RTX annotator returns the frame from 2 render calls earlier (sharp step test). To read an
  image that matches the physics state: after the physics steps, do 3 render-only updates, then read.
- 12-08 (phase 2): in our recorder `world.step(render=True)` advanced NO physics time, so 12 steps per frame gave
  11/120 s (everything 9 % fast). Step physics with `render=False`, render separately, and assert sim dt per frame.
- 12-08 (phase 2, measured): render without stepping physics with `world.render()` (0 physics steps, 0 lag after 3
  calls). `world.step(render=True)` adds 2 physics steps; pausing the timeline froze later physics. Recipe per frame:
  12 x `world.step(render=False)`, then 3 x `world.render()`, then read the annotators; assert 0.1 s and 12 steps.
- 12-08 (phase 2): a teleported pose reaches the renderer only after a physics step.
- 12-08 (phase 2): ffmpeg in a background tmux job can hang reading the terminal: use `-nostdin`, stdin DEVNULL, a
  timeout. Write episodes to `<name>.partial` and rename on close.
- 12-08 (phase 2): count physics steps per frame with a physics callback and fail the run on any mismatch.
- 12-08 (phase 2): with perfect state a closed-loop insert converges to under 1 um and never touches the bore. Add a
  pose-estimate bias (+-1 mm, +-0.5 deg) to get realistic contact.
- 12-08 (phase 2): read slip at the grasp point plus degrees: at the cap tip 2.7 deg of grasp rotation reads 7.3 mm.
- 12-08 (phase 2): check fingertip clearance against part geometry before sampling grasp depth (closed Gen3 Lite
  tips sat 1-2 mm below the cap head at the real grasp and hit the flange, pressing the cap into the table at 128 N).
- 12-08 (phase 2): Kit swallows Python exceptions and exits 0: take the exit code from the log. Don't edit a job
  script while bash is running it.
- 12-08 (phase 3): 2-3 concurrent RENDER processes on GPU 2 break frame-exact images (lag 1 at the lag test with
  N=2, a mid-episode 1-frame lag with N=3). Only one render process per GPU. Scale with parallel physics (GPU 1/CPU)
  and render the recorded trajectories one at a time.
- 12-08 (phase 3): CPU PhysX is bit-deterministic across processes and process counts, so open-loop replay can rebuild
  the exact start from the seed. Path-traced JPEGs are never byte-identical: compare by pixel difference.
- 12-08 (phase 3): physics-only episodes scale to ~4 processes (88/h); 6 saturate 32 threads. Split method (parallel
  physics + 1 replay-render process) ~53 episodes/h vs 16/h live.
- 12-08 (phase 3): a one-shot IK solve from a reference pose can silently jump to another branch (dock yaw > +6 deg
  put joint_4 at its limit). Use IK continuation plus a joint-limit check, and bound the draws.
- 12-08 (phase 3): with a force guard active, a lock that starts preloaded freezes: back off 1 mm first.
- 12-08 (phase 3): retention tests need a negative control (locked cap moved 4.8 mm under 5 N; unlocked 125 mm).
- 12-08: a remote link can look up while it is dead. Run long waits on the server, not from a local loop.
- 12-08 (factory): converted Gen3 Lite 2F (instanced finger colliders): a fingertip-only top grasp on a 40 mm box stalls at 0.48 rad and the part is squeezed out on lift (gripper jumps to 0.80), regardless of speed, 5 N m grip or pad mu 1.5. Grasp deeper in the fingers; fingertip contact on box edges pops parts out.
