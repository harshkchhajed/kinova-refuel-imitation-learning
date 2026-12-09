#!/usr/bin/env python3
"""snap.py OUT.png [TOPIC]: save one frame of a sim camera (default /sim/obs_cam)."""
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

rclpy.init()
n = Node('snap_tool', parameter_overrides=[Parameter('use_sim_time', value=True)])
got = []
n.create_subscription(Image, sys.argv[2] if len(sys.argv) > 2 else '/sim/obs_cam', got.append, 10)
t0 = time.monotonic()
while len(got) < 2 and time.monotonic() - t0 < 20:
    rclpy.spin_once(n, timeout_sec=0.05)
if not got:
    sys.exit('no image')
import cv2  # noqa: E402  (after the subscription: keep OpenCV's libs out of the DDS start-up)
import numpy as np  # noqa: E402
m = got[-1]
img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
cv2.imwrite(sys.argv[1], img[:, :, ::-1] if m.encoding.startswith('rgb') else img)
print(sys.argv[1])
