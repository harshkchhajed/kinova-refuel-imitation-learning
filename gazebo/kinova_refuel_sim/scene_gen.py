#!/usr/bin/env python3
"""Random refuel scenes for Gazebo Fortress (learning stand-ins until the real STLs arrive, 2026-12-05).

Parts (real physics: Coulomb friction, plain masses, no attach tricks in the world file):
  peg_cyl   cylinder d 50 mm x 150 mm, 0.12 kg, ArUco id 1 centred on its top    (stands for cap 1)
  peg_box   cuboid 50 x 50 x 150 mm, 0.15 kg, ArUco id 3 centred on its top       (stands for cap 3)
  dock_2    block 160 x 160 x 90 mm, round socket d 56 mm (3 mm radial clearance), 70 mm deep, tag id 2 on top
  dock_4    same block, square socket 56 x 56 mm, tag id 4 on top
  Pairing as on the real rig: dock 2 <- peg_cyl (id 1), dock 4 <- peg_box (id 3).
Layout: robot base at the origin, 43 mm above the table top (real: table_top_z -0.043 in base_link). Parts are placed
in the reachable annulus r 0.30-0.46 m, bearing -75..+75 deg (in front of the robot), at least 0.17 m apart, random yaw.

    scene_gen --seed 7 --out worlds/scene_7.sdf      # writes the world and worlds/scene_7.json (ground truth)
"""
import argparse
import json
import math
import os
import random

TABLE_Z = 0.0                 # table top in the world; the robot base sits at BASE_Z
BASE_Z = 0.043
TAG_SIZE = {1: 0.040, 2: 0.0501, 3: 0.030, 4: 0.050}   # black square (m), = refuel_hw perception_hw.yaml
TAG_MARGIN = 0.10             # white quiet zone per side, x black square (make_aruco.py MARGIN)
PEG_H, PEG_W = 0.150, 0.050
DOCK_W, DOCK_H, SOCKET, SOCKET_DEPTH = 0.160, 0.090, 0.056, 0.070


def tex(tag_id):
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (os.path.join(here, '..', 'models'), os.path.join(here, '..', 'share', 'kinova_refuel_sim', 'models')):
        p = os.path.abspath(os.path.join(root, f'aruco_{tag_id}', 'materials', 'textures', f'aruco_{tag_id}.png'))
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'aruco_{tag_id}.png: run tools/make_aruco.py')


def inertia_box(m, x, y, z):
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def tag_visual(tag_id, z_top):
    side = TAG_SIZE[tag_id] * (1 + 2 * TAG_MARGIN)
    return f"""
      <visual name="tag_{tag_id}">
        <pose>0 0 {z_top + 0.0005:.4f} 0 0 0</pose>
        <geometry><box><size>{side:.4f} {side:.4f} 0.001</size></box></geometry>
        <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>
          <pbr><metal><albedo_map>{tex(tag_id)}</albedo_map><roughness>1</roughness><metalness>0</metalness></metal></pbr>
        </material>
      </visual>"""


def surface(mu=1.0):
    return f'<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>'


def peg(name, kind, tag_id, x, y, yaw):
    m = 0.12 if kind == 'cyl' else 0.15
    geom = (f'<cylinder><radius>{PEG_W / 2}</radius><length>{PEG_H}</length></cylinder>' if kind == 'cyl'
            else f'<box><size>{PEG_W} {PEG_W} {PEG_H}</size></box>')
    ix, iy, iz = inertia_box(m, PEG_W, PEG_W, PEG_H)
    colour = '0.55 0.6 0.65 1' if kind == 'cyl' else '0.2 0.45 0.8 1'
    return f"""
    <model name="{name}">
      <pose>{x:.4f} {y:.4f} {TABLE_Z + PEG_H / 2 + 0.001:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <inertial><mass>{m}</mass><inertia><ixx>{ix:.6f}</ixx><iyy>{iy:.6f}</iyy><izz>{iz:.6f}</izz></inertia></inertial>
        <collision name="c"><geometry>{geom}</geometry>{surface(1.0)}</collision>
        <visual name="v"><geometry>{geom}</geometry><material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material></visual>{tag_visual(tag_id, PEG_H / 2)}
      </link>
    </model>"""


def dock(name, kind, tag_id, x, y, yaw):
    """Static block with a socket from the top. Socket walls are boxes (square) or a 24-sided ring (round)."""
    parts, wall = [], (DOCK_W - SOCKET) / 2
    base_t = DOCK_H - SOCKET_DEPTH
    parts.append(('floor', 0, 0, base_t / 2, DOCK_W, DOCK_W, base_t, 0))
    zc, hh = base_t + SOCKET_DEPTH / 2, SOCKET_DEPTH
    if kind == 'box':
        off = SOCKET / 2 + wall / 2
        parts += [('wx+', off, 0, zc, wall, DOCK_W, hh, 0), ('wx-', -off, 0, zc, wall, DOCK_W, hh, 0),
                  ('wy+', 0, off, zc, SOCKET, wall, hh, 0), ('wy-', 0, -off, zc, SOCKET, wall, hh, 0)]
    else:
        n, r_in = 24, SOCKET / 2
        seg = 2 * r_in * math.tan(math.pi / n) + 0.002
        for k in range(n):                               # thin ring of the round bore
            a = 2 * math.pi * k / n
            r = r_in + 0.005
            parts.append((f'r{k}', r * math.cos(a), r * math.sin(a), zc, 0.010, seg, hh, a))
        hole = 2 * (r_in + 0.010)                        # square opening the ring sits in
        w2 = (DOCK_W - hole) / 2
        off = hole / 2 + w2 / 2
        parts += [('ox+', off, 0, zc, w2, DOCK_W, hh, 0), ('ox-', -off, 0, zc, w2, DOCK_W, hh, 0),
                  ('oy+', 0, off, zc, hole, w2, hh, 0), ('oy-', 0, -off, zc, hole, w2, hh, 0)]
    shapes = ''.join(
        f"""
        <collision name="{p[0]}"><pose>{p[1]:.4f} {p[2]:.4f} {p[3]:.4f} 0 0 {p[7]:.4f}</pose>
          <geometry><box><size>{p[4]:.4f} {p[5]:.4f} {p[6]:.4f}</size></box></geometry>{surface(0.6)}</collision>
        <visual name="v{p[0]}"><pose>{p[1]:.4f} {p[2]:.4f} {p[3]:.4f} 0 0 {p[7]:.4f}</pose>
          <geometry><box><size>{p[4]:.4f} {p[5]:.4f} {p[6]:.4f}</size></box></geometry>
          <material><ambient>0.75 0.6 0.4 1</ambient><diffuse>0.75 0.6 0.4 1</diffuse></material></visual>"""
        for p in parts)
    # tag on the top surface, in the corner away from the socket (+x +y quadrant of the block)
    t = DOCK_W / 2 - (TAG_SIZE[tag_id] * (1 + 2 * TAG_MARGIN)) / 2 - 0.003
    tag = tag_visual(tag_id, DOCK_H).replace('<pose>0 0', f'<pose>{t:.4f} {t:.4f}', 1)
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {TABLE_Z:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">{shapes}{tag}
      </link>
    </model>"""


WORLD = """<?xml version="1.0"?>
<sdf version="1.8">
  <world name="refuel">
    <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.8 0.8 0.85 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows><visualize>false</visualize><pose>0 0 3 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.3 0.2 -1</direction>
    </light>
    <!-- Observer camera (/sim/obs_cam, 640x480 @ 2 Hz), front-left of the workspace. Also starts rendering with the
         world: Fortress crashes (ogre2) when the first sensor only arrives with the spawned robot. -->
    <model name="obs_cam"><static>true</static><pose>0.95 -0.75 0.65 0 0.507 2.285</pose><link name="l">
      <sensor name="obs" type="camera"><always_on>1</always_on><update_rate>2</update_rate><topic>obs_cam</topic>
        <camera><horizontal_fov>1.0</horizontal_fov><image><width>640</width><height>480</height></image>
          <clip><near>0.05</near><far>5</far></clip></camera></sensor></link></model>
    <model name="table">
      <static>true</static>
      <link name="link">
        <collision name="c"><pose>0.3 0 -0.025 0 0 0</pose><geometry><box><size>1.6 1.6 0.05</size></box></geometry>{table_surface}</collision>
        <visual name="v"><pose>0.3 0 -0.025 0 0 0</pose><geometry><box><size>1.6 1.6 0.05</size></box></geometry>
          <material><ambient>0.78 0.55 0.33 1</ambient><diffuse>0.78 0.55 0.33 1</diffuse></material></visual>
      </link>
    </model>{models}
  </world>
</sdf>
"""


def layout(seed, n_items=4, r=(0.30, 0.46), bearing=(-75.0, 75.0), min_sep=0.17, keep_out_r=0.24):
    rng = random.Random(seed)
    pts = []
    for _ in range(2000):
        if len(pts) == n_items:
            break
        rad = rng.uniform(*r)
        b = math.radians(rng.uniform(*bearing))
        x, y = rad * math.cos(b), rad * math.sin(b)
        if math.hypot(x, y) < keep_out_r or any(math.hypot(x - px, y - py) < min_sep for px, py in pts):
            continue
        pts.append((x, y))
    if len(pts) < n_items:
        raise RuntimeError('no layout found')
    return pts, rng


def make(seed):
    pts, rng = layout(seed)
    rng.shuffle(pts)
    items = [('peg_cyl', 'peg', 'cyl', 1), ('peg_box', 'peg', 'box', 3), ('dock_2', 'dock', 'cyl', 2),
             ('dock_4', 'dock', 'box', 4)]
    models, truth = '', {'seed': seed, 'base_z_above_table': BASE_Z, 'items': {}}
    for (name, what, kind, tag_id), (x, y) in zip(items, pts):
        yaw = rng.uniform(-math.pi, math.pi)
        models += peg(name, kind, tag_id, x, y, yaw) if what == 'peg' else dock(name, 'box' if kind == 'box' else 'cyl',
                                                                                 tag_id, x, y, yaw)
        truth['items'][name] = {'type': what, 'shape': kind, 'tag_id': tag_id, 'x': round(x, 4), 'y': round(y, 4),
                                'yaw': round(yaw, 4)}
    truth['pairs'] = {'peg_cyl': 'dock_2', 'peg_box': 'dock_4'}
    return WORLD.format(models=models, table_surface=surface(0.8)), truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    world, truth = make(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.write(world)
    with open(os.path.splitext(args.out)[0] + '.json', 'w') as fh:
        json.dump(truth, fh, indent=1)
    print(f'{args.out}: ' + ', '.join(f"{n} ({v['x']:+.2f}, {v['y']:+.2f})" for n, v in truth['items'].items()))


if __name__ == '__main__':
    main()
