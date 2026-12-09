#!/usr/bin/env python3
"""ArUco textures for the sim (DICT_4X4_50, as refuel_perception_hw tag_pose.yaml). Each PNG is the marker's
black square plus a white quiet zone of MARGIN x the square on every side, so a plate of
side = square * (1 + 2 * MARGIN) shows the black square at its real size.
    python3 tools/make_aruco.py            -> models/aruco_<id>/materials/textures/aruco_<id>.png"""
import os
import cv2
import numpy as np

MARGIN = 0.10
PX = 400                       # black square in pixels
IDS = {1: 0.040, 2: 0.0501, 3: 0.030, 4: 0.050}   # id -> black square (m), perception_hw.yaml size_ids/values

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for i, side in IDS.items():
    m = cv2.aruco.generateImageMarker(d, i, PX) if hasattr(cv2.aruco, 'generateImageMarker') else cv2.aruco.drawMarker(d, i, PX)
    pad = int(PX * MARGIN)
    img = np.full((PX + 2 * pad, PX + 2 * pad), 255, np.uint8)
    img[pad:pad + PX, pad:pad + PX] = m
    out = os.path.join(here, 'models', f'aruco_{i}', 'materials', 'textures')
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, f'aruco_{i}.png'), img)
    print(f'aruco_{i}: black square {side * 1000:.1f} mm, plate {side * (1 + 2 * MARGIN) * 1000:.1f} mm')
