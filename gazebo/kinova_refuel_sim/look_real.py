#!/usr/bin/env python3
"""Realistic look for demo videos (12-06): PBR materials, procedural textures (tools/make_textures.py), shadows,
key + fill lights, a lab room (floor, walls, table legs), fuel-station colours (yellow caps with black heads, blue
port locks, grey painted docks). VISUALS ONLY: no collision, mass or friction changes (the physics of a demo run is
the same as the data runs). Applied by scene_real --look real."""
import os
import re

TEX = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'look_real', 'textures'))


def mat(rgb=None, tex=None, rough=0.7, metal=0.0):
    c = rgb or '1 1 1 1'
    albedo = f'<albedo_map>{TEX}/{tex}</albedo_map>' if tex else ''
    return (f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.1 0.1 0.1 1</specular>'
            f'<pbr><metal>{albedo}<roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr></material>')


def plain(c):
    return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>'


def box_visual(name, pose, size, material):
    return (f'<visual name="{name}"><pose>{pose}</pose><geometry><box><size>{size}</size></box></geometry>'
            f'{material}</visual>')


ROOM = """
    <model name="room"><static>true</static><link name="l">
      {floor}{walls}{legs}
    </link></model>"""


def apply(world):
    w = world.replace('<shadows>false</shadows>', '<shadows>true</shadows>')
    w = w.replace('<ambient>0.6 0.6 0.6 1</ambient><background>0.8 0.8 0.85 1</background>',
                  '<ambient>0.35 0.35 0.37 1</ambient><background>0.86 0.88 0.9 1</background>')
    w = w.replace('<cast_shadows>false</cast_shadows><visualize>false</visualize><pose>0 0 3 0 0 0</pose>',
                  '<cast_shadows>true</cast_shadows><visualize>false</visualize><pose>0 0 3 0 0 0</pose>')
    lights = """
    <light type="point" name="fill_left"><cast_shadows>false</cast_shadows><pose>0.4 1.2 1.6 0 0 0</pose>
      <diffuse>0.45 0.45 0.47 1</diffuse><specular>0.05 0.05 0.05 1</specular>
      <attenuation><range>6</range><constant>0.6</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation></light>
    <light type="point" name="fill_right"><cast_shadows>false</cast_shadows><pose>0.4 -1.2 1.6 0 0 0</pose>
      <diffuse>0.4 0.4 0.42 1</diffuse><specular>0.05 0.05 0.05 1</specular>
      <attenuation><range>6</range><constant>0.6</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation></light>"""
    w = w.replace('    <!-- Observer camera', lights + '\n    <!-- Observer camera', 1)
    w = w.replace(plain('0.78 0.55 0.33 1'), mat(tex='wood.png', rough=0.55))          # table top
    # colour scheme (user 12-06: new colours for the pipe and the dock): fuel-station style. Caps: safety-yellow
    # body, matte black head; port locks: anodised blue; dock box / panel: light grey painted steel
    w = w.replace(plain('0.72 0.56 0.38 1'), mat('0.72 0.74 0.76 1', rough=0.45, metal=0.3))   # dock box / panel
    w = w.replace(plain('0.95 0.95 0.92 1'), mat('0.1 0.28 0.62 1', rough=0.35, metal=0.5))    # port locks
    for c in ('0.55 0.57 0.6 1', '0.25 0.45 0.85 1'):                                           # cap bodies
        w = w.replace(plain(c), mat('0.95 0.72 0.05 1', rough=0.5))
    # blue printed head on each cap (the real caps in the lab photo): a visual over the head collision box
    def head(mo):
        pose, size = mo.group(1), mo.group(2)
        sx, sy, sz = (float(v) + 0.0008 for v in size.split())
        return mo.group(0) + box_visual('head_cover', pose, f'{sx:.4f} {sy:.4f} {sz:.4f}', mat('0.06 0.06 0.07 1',
                                                                                               rough=0.6))
    w = re.sub(r'<collision name="head"><pose>([^<]+)</pose><geometry><box><size>([^<]+)</size></box></geometry>'
               r'.*?</collision>', head, w)
    floor = box_visual('floor', '0.3 0 -0.76 0 0 0', '8 8 0.02', mat(tex='concrete.png', rough=0.85))
    walls = ''.join(box_visual(f'wall{k}', p, s, mat(tex='wall.png', rough=0.95)) for k, (p, s) in enumerate((
        ('3.3 0 0.75 0 0 0', '0.05 8 3'), ('-2.7 0 0.75 0 0 0', '0.05 8 3'), ('0.3 3.5 0.75 0 0 0', '8 0.05 3'),
        ('0.3 -3.5 0.75 0 0 0', '8 0.05 3'))))
    legs = ''.join(box_visual(f'leg{k}', f'{x} {y} -0.4 0 0 0', '0.05 0.05 0.7', mat('0.2 0.2 0.22 1', rough=0.4,
                                                                                      metal=0.6))
                   for k, (x, y) in enumerate(((-0.45, -0.75), (-0.45, 0.75), (1.05, -0.75), (1.05, 0.75))))
    return w.replace('\n  </world>', ROOM.format(floor=floor, walls=walls, legs=legs) + '\n  </world>', 1)
