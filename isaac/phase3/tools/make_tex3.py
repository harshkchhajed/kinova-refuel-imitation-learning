"""Laptop (OpenCV with aruco): phase 3 textures, generated locally (no downloads).
-> assets/tex3/tex3_00..23.png (procedural: wood, speckle, checker, stripes, tiles, marble, crosshatch, concrete),
   assets/tex3/white.png (plain colours = white texture x tint), assets/aruco_4x4_50_id5..19.png (random-tag pool,
   same layout as phase 1: black 600 px on 840 px paper). Deterministic (seed 3)."""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, 'assets', 'tex3'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(3)
S = 512


def noise(scale):
    n = rng.random((max(2, S // scale), max(2, S // scale))).astype(np.float32)
    return cv2.resize(n, (S, S), interpolation=cv2.INTER_CUBIC)


def fbm():
    return sum(noise(s) * w for s, w in ((128, 0.5), (32, 0.3), (8, 0.15), (2, 0.05)))


def colourize(g, c0, c1):
    g = np.clip(g, 0, 1)[..., None]
    return (np.array(c0) * (1 - g) + np.array(c1) * g)


def rc():
    return rng.uniform(0.1, 0.95, 3)


makers = []
makers.append(lambda: colourize(0.5 + 0.3 * np.sin(np.linspace(0, rng.uniform(20, 60) * np.pi, S))[None, :] + 0.4 * cv2.resize(rng.random((64, 8)).astype(np.float32), (S, S)), rc() * 0.5, rc()))   # wood
makers.append(lambda: colourize(fbm() + rng.normal(0, 0.08, (S, S)), rc(), rc()))                                            # concrete
makers.append(lambda: colourize(((np.indices((S, S)) // int(rng.integers(16, 96))).sum(0) % 2).astype(float), rc(), rc()))  # checker
makers.append(lambda: colourize((np.indices((S, S))[int(rng.integers(0, 2))] // int(rng.integers(6, 40)) % 2).astype(float) * 0.8 + 0.1 * noise(8), rc(), rc()))  # stripes
def tiles():
    t = np.full((S, S), 0.8, np.float32) + rng.normal(0, 0.04, (S, S)).astype(np.float32); k = int(rng.integers(48, 160))
    t[(np.arange(S) % k) < 5, :] = 0.15; t[:, (np.arange(S) % k) < 5] = 0.15
    return colourize(t, rc() * 0.4, rc())
makers.append(tiles)
makers.append(lambda: colourize(0.5 + 0.5 * np.sin(np.linspace(0, 12, S)[None, :] + 6 * fbm()), rc(), rc()))                   # marble
makers.append(lambda: colourize(0.5 + 0.25 * np.sin(np.indices((S, S)).sum(0) * 0.6) + 0.25 * np.sin((np.indices((S, S))[0] - np.indices((S, S))[1]) * 0.6), rc(), rc()))  # crosshatch
makers.append(lambda: colourize((rng.random((S, S)) < rng.uniform(0.01, 0.08)).astype(float) * 0.9 + 0.1 * fbm(), rc(), rc()))  # speckle
for i in range(24):
    img = makers[i % len(makers)]()
    cv2.imwrite(os.path.join(OUT, f'tex3_{i:02d}.png'), np.clip(img * 255, 0, 255).astype(np.uint8))
cv2.imwrite(os.path.join(OUT, 'white.png'), np.full((4, 4, 3), 255, np.uint8))
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for tid in range(5, 20):
    b, P = 600, 840
    img = np.full((P, P), 255, np.uint8); o = (P - b) // 2; img[o:o + b, o:o + b] = cv2.aruco.drawMarker(d, tid, b)
    cv2.imwrite(os.path.join(HERE, 'assets', f'aruco_4x4_50_id{tid}.png'), img)
print('textures in', OUT)
