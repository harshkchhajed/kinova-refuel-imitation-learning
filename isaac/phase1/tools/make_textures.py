"""Laptop: ArUco tag textures (DICT_4X4_50, black square = 5/7 of the paper) + two procedural textures for v2."""
import cv2, numpy as np, os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for tid in [0, 1, 2, 3, 4]:
    b, P = 600, 840                       # black 600 px on 840 px paper -> black_frac 0.7142857
    img = np.full((P, P), 255, np.uint8); o = (P - b) // 2; img[o:o + b, o:o + b] = cv2.aruco.drawMarker(d, tid, b)
    cv2.imwrite(os.path.join(out, f'aruco_4x4_50_id{tid}.png'), img)
rng = np.random.default_rng(0)
# dark wood: stretched noise stripes
n = cv2.resize(rng.random((64, 8)).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)
g = 0.5 + 0.5 * np.sin(np.linspace(0, 40 * np.pi, 512))[None, :] * 0.3 + n * 0.4
wood = np.stack([0.10 + 0.08 * g, 0.18 + 0.12 * g, 0.30 + 0.18 * g], -1)      # BGR
cv2.imwrite(os.path.join(out, 'tex_wood_dark.png'), np.clip(wood * 255, 0, 255).astype(np.uint8))
# floor tiles: grey tiles with dark grout + speckle
t = np.full((512, 512), 0.62, np.float32) + rng.normal(0, 0.03, (512, 512)).astype(np.float32)
t[:8, :] = t[:, :8] = 0.25
cv2.imwrite(os.path.join(out, 'tex_floor_tiles.png'), np.clip(np.stack([t * 0.95, t, t * 1.02], -1) * 255, 0, 255).astype(np.uint8))
print('textures in', os.path.abspath(out))
