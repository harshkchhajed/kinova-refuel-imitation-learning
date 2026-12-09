#!/usr/bin/env python3
"""Procedural PBR-ish textures for the realistic demo look (12-06): wood table, cardboard, matte PLA (layer lines),
concrete floor, painted wall. No downloads: numpy noise only. Writes models/look_real/textures/*.png"""
import os

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'look_real', 'textures')
rng = np.random.default_rng(7)


def smooth_noise(h, w, scale, octaves=4):
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(2, int(scale / (2 ** o)))
        small = rng.random((h // s + 2, w // s + 2)).astype(np.float32)
        acc += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    return acc / tot


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name), np.clip(img, 0, 255).astype(np.uint8))


def wood(h=2048, w=2048):
    n = smooth_noise(h, w, 256, 3)
    y = np.linspace(0, 1, h)[:, None]
    rings = np.sin((y * 160 + n * 1.5) * np.pi) * 0.5 + 0.5       # straight grain along x, mild waviness
    streak = smooth_noise(h, w, 6, 2)
    base = np.array([120, 170, 205], np.float32)                    # BGR pale maple / butcher block
    dark = np.array([95, 145, 185], np.float32)
    t = (0.55 * rings + 0.45 * streak)[..., None]
    return base * (1 - t) + dark * t


def cardboard(h=512, w=512):
    n = smooth_noise(h, w, 32)
    fl = (np.sin(np.linspace(0, 60 * np.pi, w))[None, :] * 0.5 + 0.5) * 0.08   # flute ridges
    t = (0.15 * n + fl)[..., None]
    base = np.array([95, 140, 185], np.float32)                     # kraft brown
    img = base * (1 - t) + base * 0.75 * t
    return img + rng.normal(0, 3, (h, w, 1))


def pla(rgb, h=512, w=512):
    lines = (np.sin(np.linspace(0, 512 * np.pi / 2, h))[:, None] * 0.5 + 0.5) * 0.06   # 0.2 mm layer lines
    base = np.array(rgb[::-1], np.float32)
    img = base * (1 - lines[..., None]) + rng.normal(0, 2, (h, w, 1))
    return np.repeat(img if img.shape[1] == w else img, 1, axis=1)


def concrete(h=1024, w=1024):
    n = smooth_noise(h, w, 128) * 0.6 + smooth_noise(h, w, 8, 2) * 0.4
    return np.repeat((150 + 40 * (n - 0.5))[..., None], 3, axis=2) + rng.normal(0, 4, (h, w, 1))


def wall(h=512, w=512):
    n = smooth_noise(h, w, 64)
    return np.dstack([228 + 6 * n, 232 + 6 * n, 235 + 6 * n])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    save('wood.png', wood())
    save('cardboard.png', cardboard())
    save('pla_grey.png', pla((150, 152, 155)))
    save('pla_blue.png', pla((40, 90, 200)))
    save('pla_white.png', pla((235, 235, 230)))
    save('concrete.png', concrete())
    save('wall.png', wall())
    print('textures ->', os.path.abspath(OUT), sorted(os.listdir(OUT)))
