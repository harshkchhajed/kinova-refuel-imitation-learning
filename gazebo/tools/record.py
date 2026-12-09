#!/usr/bin/env python3
"""record.py OUT_DIR [SECONDS] [TOPIC]: save every frame of a sim camera as PNG (default /sim/obs_cam, until Ctrl+C
or SECONDS). Make a video: ffmpeg -framerate 8 -i OUT_DIR/%05d.png -pix_fmt yuv420p out.mp4"""
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

out = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
os.makedirs(out, exist_ok=True)
rclpy.init()
n = Node('record_tool', parameter_overrides=[Parameter('use_sim_time', value=True)])
frames = []
n.create_subscription(Image, sys.argv[3] if len(sys.argv) > 3 else '/sim/obs_cam', frames.append, 10)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
k, t0 = 0, time.monotonic()
try:
    while time.monotonic() - t0 < secs:
        rclpy.spin_once(n, timeout_sec=0.1)
        while frames:
            m = frames.pop(0)
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
            cv2.imwrite(os.path.join(out, f'{k:05d}.png'), img[:, :, ::-1] if m.encoding.startswith('rgb') else img)
            k += 1
except KeyboardInterrupt:
    pass
print(f'{k} frames in {out}')
