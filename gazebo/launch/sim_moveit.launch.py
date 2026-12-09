# Copyright (c) 2024 PickNik, Inc.
# Licensed under the Apache License, Version 2.0 (see gazebo/LICENSE).
# Adapted from kinova_gen3_lite_moveit_config/launch/sim.launch.py in Kinova's ros2_kortex.
# Modified 2026 by Harsh Chhajed: this package's moveit_controllers.yaml.
"""move_group + RViz for the Gen3 Lite Fortress sim (kortex_bringup kortex_sim_control), with this package's
moveit_controllers.yaml (see its header). Same as kinova_gen3_lite_moveit_config sim.launch.py otherwise."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    here = get_package_share_directory('kinova_refuel_sim')
    mappings = {'robot_ip': 'xxx.yyy.zzz.www', 'use_fake_hardware': 'false', 'gripper': 'gen3_lite_2f',
                'dof': '6', 'sim_ignition': 'true', 'moveit_active': 'true'}
    cfg = (MoveItConfigsBuilder('gen3_lite_gen3_lite_2f', package_name='kinova_gen3_lite_moveit_config')
           .robot_description(mappings=mappings)
           .trajectory_execution(file_path=os.path.join(here, 'config', 'moveit_controllers.yaml'))
           .planning_scene_monitor(publish_robot_description=True, publish_robot_description_semantic=True)
           .planning_pipelines(pipelines=['ompl', 'pilz_industrial_motion_planner'])
           .to_moveit_configs())
    sim_time = {'use_sim_time': True}
    rviz = LaunchConfiguration('launch_rviz')
    return LaunchDescription([
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             parameters=[cfg.to_dict(), sim_time]),
        Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(rviz),
             arguments=['-d', os.path.join(get_package_share_directory('kinova_gen3_lite_moveit_config'),
                                           'config', 'moveit.rviz')],
             parameters=[cfg.robot_description, cfg.robot_description_semantic, cfg.planning_pipelines,
                         cfg.robot_description_kinematics, cfg.joint_limits, sim_time]),
    ])
