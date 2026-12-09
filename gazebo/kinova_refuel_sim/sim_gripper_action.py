#!/usr/bin/env python3
"""GripperCommand action for the Fortress sim, real-Kortex behaviour (2026-12-05).

Serves /gen3_lite_2f_gripper_controller/gripper_cmd on top of a forward position controller
(/gen3_lite_2f_gripper_controller/commands). Like the real gripper it KEEPS pushing toward the goal after the fingers
stop on an object (so the sim friction grasp holds); it reports reached_goal when within goal_tolerance and stalled
when the finger stops moving short of it. Physics is untouched: the grip force comes from the joint's effort limit.
"""
import time

import rclpy
from control_msgs.action import GripperCommand
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

JOINT = 'right_finger_bottom_joint'


class SimGripper(Node):
    def __init__(self):
        super().__init__('sim_gripper_action')
        self.declare_parameter('goal_tolerance', 0.01)
        self.declare_parameter('stall_velocity', 0.01)     # rad/s
        self.declare_parameter('stall_time', 0.4)          # s below stall_velocity (after the first 0.3 s)
        self.declare_parameter('timeout', 6.0)
        self.pos, self.vel = None, 0.0
        self.last = None
        cb = ReentrantCallbackGroup()
        self.pub = self.create_publisher(Float64MultiArray, '/gen3_lite_2f_gripper_controller/commands', 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10, callback_group=cb)
        ActionServer(self, GripperCommand, '/gen3_lite_2f_gripper_controller/gripper_cmd', self.execute,
                     callback_group=cb)

    def on_js(self, m):
        if JOINT in m.name:
            i = m.name.index(JOINT)
            p = m.position[i]
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9      # sim time: right at any real-time factor
            if self.last is not None and t > self.last[1]:
                self.vel = (p - self.last[0]) / (t - self.last[1]) * 0.3 + self.vel * 0.7
            self.last = (p, t)
            self.pos = p

    def execute(self, goal_handle):
        target = goal_handle.request.command.position
        g = lambda n: float(self.get_parameter(n).value)
        self.pub.publish(Float64MultiArray(data=[target]))
        now_s = lambda: self.get_clock().now().nanoseconds * 1e-9         # node clock = sim time (use_sim_time)
        t0, still = now_s(), None
        res = GripperCommand.Result()
        while rclpy.ok():
            time.sleep(0.02)
            now = now_s()
            if self.pos is None:
                continue
            res.position, res.effort = float(self.pos), 0.0
            if abs(self.pos - target) <= g('goal_tolerance'):
                res.reached_goal, res.stalled = True, False
                break
            if now - t0 > 0.3 and abs(self.vel) < g('stall_velocity'):
                still = still or now
                if now - still >= g('stall_time'):
                    res.reached_goal, res.stalled = False, True
                    break
            else:
                still = None
            if now - t0 > g('timeout'):
                res.reached_goal, res.stalled = False, True
                break
        goal_handle.succeed()
        return res


def main():
    rclpy.init()
    n = SimGripper()
    ex = MultiThreadedExecutor()
    ex.add_node(n)
    ex.spin()


if __name__ == '__main__':
    main()
