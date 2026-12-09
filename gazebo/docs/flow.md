# Flow (kinova_refuel_sim)

scene_gen (seed) -> worlds/scene_N.sdf + .json (ground truth)
  -> runs/start_refuel.sh WORLD : ros2 launch kinova_refuel_sim sim.launch.py (Fortress, robot + D405, controllers,
     sim_gripper_action, bridges) -> sim_moveit.launch.py (move_group) -> refuel_grasp_hw arm_services (table in scene)
  -> agent tools: ros2 run refuel_grasp_hw ra {state, look, scan, joints, pose, line, rel, rotate, grip, truth}
  -> runs/stop_sim.sh
Topics: /camera/camera/color/image_raw, /camera/camera/aligned_depth_to_color/image_raw, /camera/camera/color/camera_info
(real names), /sim/obs_cam (observer), /sim/model_poses (ground truth, scoring only).
