# Copyright (c) 2021 PickNik, Inc.
# Licensed under the Apache License, Version 2.0 (see gazebo/LICENSE).
# Adapted from kortex_bringup/launch/kortex_sim_control.launch.py in Kinova's ros2_kortex.
# Modified 2026 by Harsh Chhajed: refuel robot (wrist D405) and world, gripper re-zero, robot-level sensor system removed, camera and pose bridges.
"""Refuel physics sim on Humble / Gazebo Fortress: Gen3 Lite + 2F + wrist D405 (urdf/gen3_lite_refuel.urdf.xacro) in a
scene world (kinova_refuel_sim scene_gen), ros2_control (joint_trajectory_controller, gen3_lite_2f_gripper_controller),
camera bridged to the real RealSense topic names, model poses on /sim/model_poses (ground truth, evaluation only).
Based on kortex_bringup kortex_sim_control.launch.py (Apache-2.0), with this package's robot and world.

    ros2 launch kinova_refuel_sim sim.launch.py world:=/abs/path/scene_1.sdf gui:=true
"""
import os
import re

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node

BASE_Z = 0.043      # robot base above the table top (scene_gen BASE_Z)


OPEN_Q = 0.80          # kortex URDF finger angle used as OPEN (0.96 = its limit jams the fingers at spawn; its 0 brings the tips together)


TIP_ZERO = 0.149 - 0.676 * OPEN_Q      # real tip = -0.676 q + 0.149 = 0.676 n + TIP_ZERO with n = OPEN_Q - q (independent review 12-05)


def _rot_origin(joint_xml, axis_sign, angle):
    """Rotate a joint's origin about its own axis (local z, sign axis_sign) by angle: re-zeroes the joint."""
    from scipy.spatial.transform import Rotation
    m = re.search(r'rpy="([^"]+)"', joint_xml)
    r0 = Rotation.from_euler('xyz', [float(v) for v in m.group(1).split()])
    r1 = r0 * Rotation.from_euler('z', axis_sign * angle)
    rpy = ' '.join(f'{v:.6f}' for v in r1.as_euler('xyz'))
    return joint_xml.replace(m.group(0), f'rpy="{rpy}"', 1)


def _set_limits(joint_xml, lo, hi):
    return re.sub(r'lower="[^"]+" upper="[^"]+"', f'lower="{lo:.4f}" upper="{hi:.4f}"', joint_xml, count=1)


def fix_gripper(urdf):
    """Give the sim 2F gripper the REAL command convention (0.0 = open, ~0.7 = closed on air), with the real linkage.
    kortex_description's URDF finger angle q runs the other way (q = 0 brings the tips together, OPEN_Q opens them) and
    its Fortress ros2_control mimics the tips with -1 and no offset. New joint variable n = OPEN_Q - q:
      right bottom: axis flipped, zero at q = OPEN_Q                      -> n
      left bottom : q_left = -q = n - OPEN_Q, zero shifted by -OPEN_Q     -> n          (mimic multiplier +1)
      tips        : real tip = -0.676 q + 0.149 = 0.676 n + TIP_ZERO, zero shifted by TIP_ZERO -> 0.676 n (multiplier 0.676)
    Geometry, masses and meshes are unchanged; only joint zeros, directions and limits move."""
    def joint(name):
        return re.search(rf'<joint name="{name}" type="revolute">.*?</joint>', urdf, flags=re.S).group(0)
    rb = joint('right_finger_bottom_joint')
    rb2 = _set_limits(_rot_origin(rb, 1.0, OPEN_Q).replace('<axis xyz="0 0 1"/>', '<axis xyz="0 0 -1"/>'),
                      -0.08, OPEN_Q + 0.09)
    lb = joint('left_finger_bottom_joint')
    lb2 = _set_limits(_rot_origin(lb, 1.0, -OPEN_Q), -0.08, OPEN_Q + 0.09)   # margin below open: no hard stop at 0
    urdf = urdf.replace(rb, rb2).replace(lb, lb2)
    for name, sign in (('right_finger_tip_joint', 1.0), ('left_finger_tip_joint', -1.0)):     # left tip axis is -z
        t = joint(name)
        urdf = urdf.replace(t, _set_limits(_rot_origin(t, sign, TIP_ZERO), -0.10, 0.60))
    urdf = re.sub(r'(<joint name="left_finger_bottom_joint">\s*<param name="mimic">right_finger_bottom_joint</param>'
                  r'\s*<param name="multiplier">)-1(</param>)', r'\g<1>1\g<2>', urdf)
    urdf = re.sub(r'(<joint name="(?:right|left)_finger_tip_joint">\s*<param name="mimic">right_finger_bottom_joint</param>'
                  r'\s*<param name="multiplier">)-1(</param>)', r'\g<1>0.676\g<2>', urdf)
    return urdf


FINGER_BOXES = {   # link: (centre xyz, size xyz) in the link frame, from the STL bounding boxes (12-05)
    'right_finger_dist_link': ((-0.0217, 0.0001, 0.0), (0.0436, 0.0201, 0.0236)),
    'left_finger_dist_link': ((-0.0217, 0.0, 0.0), (0.0436, 0.0201, 0.0236)),
    # proximal links are curved: the box is narrowed to the middle 60 % across (y) so it adds no contact surface
    'right_finger_prox_link': ((-0.0204, 0.0040, 0.0), (0.0528, 0.0236, 0.0241)),
    'left_finger_prox_link': ((-0.0204, -0.0040, 0.0), (0.0528, 0.0236, 0.0241)),
}


def fix_finger_collisions(urdf):
    """Finger collision meshes -> boxes (visuals untouched). Mesh-vs-peg contacts made DART run at a real-time factor
    of ~0.015 while a peg was held (gazebo pinned at 100 % CPU)."""
    for link, (c, sz) in FINGER_BOXES.items():
        m = re.search(rf'<link name="{link}">.*?</link>', urdf, flags=re.S)
        body = m.group(0)
        box = (f'<collision><origin xyz="{c[0]} {c[1]} {c[2]}" rpy="0 0 0"/>'
               f'<geometry><box size="{sz[0]} {sz[1]} {sz[2]}"/></geometry></collision>')
        body2 = re.sub(r'<collision>.*?</collision>', box, body, count=1, flags=re.S)
        urdf = urdf.replace(body, body2)
    return urdf


def setup(context):
    share = get_package_share_directory('kinova_refuel_sim')
    world = LaunchConfiguration('world').perform(context)
    gui = LaunchConfiguration('gui').perform(context).lower() in ('1', 'true', 'yes')
    description = Command([FindExecutable(name='xacro'), ' ', os.path.join(share, 'urdf', 'gen3_lite_refuel.urdf.xacro'),
                           ' robot_ip:=xxx.yyy.zzz.www name:=gen3_lite arm:=gen3_lite dof:=6 vision:=false prefix:=""',
                           ' sim_ignition:=true gripper:=gen3_lite_2f',
                           ' simulation_controllers:=', os.path.join(share, 'config', 'ros2_controllers_sim.yaml')]).perform(context)
    # kortex_description adds its own Gazebo Sensors system (ogre1) to the robot; with the world's (ogre2) the scene is
    # built twice and the server segfaults on the first camera frame. The world's Sensors system is the one.
    description = re.sub(r'<plugin filename="libignition-gazebo-sensors-system.so".*?</plugin>', '', description, flags=re.S)
    description = fix_finger_collisions(fix_gripper(description))
    sim_time = {'use_sim_time': True}
    spawner = lambda name: Node(package='controller_manager', executable='spawner', output='screen',
                                arguments=[name, '-c', '/controller_manager'])
    jsb = spawner('joint_state_broadcaster')
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'ign_args': f'-r -v 2 {"" if gui else "-s "}{world}'}.items())
    create = Node(package='ros_gz_sim', executable='create', output='screen',
                  arguments=['-string', description, '-name', 'gen3_lite', '-allow_renaming', 'true',
                             '-x', '0', '-y', '0', '-z', str(BASE_Z)])
    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen', parameters=[sim_time],
                  arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
                             '/d405/image@sensor_msgs/msg/Image[ignition.msgs.Image',
                             '/d405/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
                             '/d405/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
                             '/obs_cam@sensor_msgs/msg/Image[ignition.msgs.Image',
                             '/world/refuel/dynamic_pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V'],
                  remappings=[('/d405/image', '/camera/camera/color/image_raw'),
                              ('/d405/camera_info', '/camera/camera/color/camera_info'),
                              ('/d405/depth_image', '/camera/camera/aligned_depth_to_color/image_raw'),
                              ('/obs_cam', '/sim/obs_cam'),
                              ('/world/refuel/dynamic_pose/info', '/sim/model_poses')])
    return [
        gz, bridge,
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description}, sim_time]),
        create, jsb,
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[
            spawner('joint_trajectory_controller'), spawner('gen3_lite_2f_gripper_controller')])),
        Node(package='kinova_refuel_sim', executable='sim_gripper_action', output='screen', parameters=[sim_time]),
    ]


def generate_launch_description():
    share = get_package_share_directory('kinova_refuel_sim')
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'scene_1.sdf')),
        DeclareLaunchArgument('gui', default_value='true'),
        OpaqueFunction(function=setup),
    ])
