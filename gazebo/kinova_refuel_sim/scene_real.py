#!/usr/bin/env python3
"""Random refuel scenes with the REAL parts (CAD STLs, 2026-12-05): two fuel caps standing on the table, two docks
(cardboard box + vertical panel, the lock on the panel face, port axis horizontal towards the robot) as on the rig.

    python3 tools/make_parts.py ~/Downloads                       # once: meshes + sizes -> models/fuel_parts
    scene_real --seed 3 --out ~/kinova_sim_ws/runs/worlds/real_3.sdf

Caps (frame: plug-tip centre, +z to the head; side arm +x, bayonet lug -x), visual = the CAD mesh, collision =
primitives from the measured sizes (body cylinder, square head, side arm, lug). Tag on the head face, centred; the
lug lies along the tag's +y (grasp_hw.yaml lug_angle_in_pipe_deg 90).
  cap_1 = Fuel Line2 (d 60), tag 1 -> dock_2 = Lock2 (bore d 63.6)     cap_3 = Cap_3 (d 80), tag 3 -> dock_4 = Lock
Locks (lock frame: entry centre, +z out of the port, +y up = keyway): collision = the bore as a ring of 3 deg boxes
with the keyway slot (20 / 25 mm wide, up) open all the way in and the lock groove (its right edge out to 45 deg: the
lug turns ~30 deg clockwise seen from the robot) open from GROOVE_FROM mm to the floor at 60 mm, all read off the CAD
by ray casts (12-05).
Dock tag (50 mm) on the panel: port entry = tag + [0.13 right, -0.1225 up, 0.085 out] (perception_hw.yaml).
Masses: printed parts, unknown -> MASS (PLA-print guess, WEIGH THEM); inertia from the mesh at uniform density.
"""
import argparse
import json
import math
import os
import random
import struct

import numpy as np

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the source scene_gen (its textures path), not an
from scene_gen import BASE_Z, TABLE_Z, WORLD, surface, tag_visual  # noqa: E402  installed copy (12-06)

MASS = {'cap_1': 0.22, 'cap_3': 0.40}           # kg, GUESS (~30 % of solid PLA); weigh the prints
PAIRS = {'cap_1': 'dock_2', 'cap_3': 'dock_4'}
TAG_OF = {'cap_1': 1, 'cap_3': 3, 'dock_2': 2, 'dock_4': 4}
LOCK_OF = {'dock_2': 'lock_2', 'dock_4': 'lock_4'}
GROOVE_FROM = {'lock_2': 0.048, 'lock_4': 0.036}   # m deep: where the lock groove starts (CAD ray map)
KEYWAY_W = {'lock_2': 0.020, 'lock_4': 0.025}   # parallel keyway slot width (CAD ray casts, 12-05; lugs 15.5 / 20)
GROOVE_FROM_DEG = 45.0                       # lock groove: the slot's left edge stays, the right edge opens to 45 deg
FLOOR = 0.060
PORT_FROM_TAG = (0.13, -0.1225, 0.085)       # [right, up, out] seen from the robot
BOX = dict(back=0.15, front=0.10, half_w=0.20, h=0.145)   # cardboard box under the lock, D frame (m)
PORT_ABOVE_BOX = 0.055                       # lock d 95 sits on the box top


def models_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (os.path.join(here, '..', 'models'), os.path.join(here, '..', 'share', 'kinova_refuel_sim', 'models')):
        if os.path.exists(os.path.join(root, 'fuel_parts', 'parts.json')):
            return os.path.abspath(root)
    raise FileNotFoundError('models/fuel_parts/parts.json: run tools/make_parts.py first')


def load_stl(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    dt = np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')])
    return np.frombuffer(b[84:], dtype=dt, count=n)['v'].reshape(-1, 3, 3).astype(float) / 1000.0


def mass_props(t, mass):
    """COM and inertia about the COM of a closed mesh at uniform density (signed tetrahedra from the origin)."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    v6 = np.einsum('ij,ij->i', a, np.cross(b, c))           # 6 x signed tet volume
    vol = v6.sum() / 6
    com = (v6[:, None] * (a + b + c)).sum(0) / (24 * vol)
    # second moments of each tet (origin, a, b, c): integral x_i x_j dV = v6/120 * (sum_k p_ki p_kj + s_i s_j)
    s = a + b + c
    C = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            C[i, j] = (v6 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j] + s[:, i] * s[:, j])).sum() / 120
    rho = mass / vol
    C = rho * C - mass * np.outer(com, com)                  # about the COM
    inertia = np.trace(C) * np.eye(3) - C
    return com, inertia


def col_box(name, xyz, size, rpy=(0, 0, 0), mu=0.4):
    pose = ' '.join(f'{v:.5f}' for v in (*xyz, *rpy))
    return (f'<collision name="{name}"><pose>{pose}</pose><geometry><box><size>{size[0]:.5f} {size[1]:.5f} '
            f'{size[2]:.5f}</size></box></geometry>{surface(mu)}</collision>')


def col_cyl(name, xyz, r, length, rpy=(0, 0, 0), mu=0.4):
    pose = ' '.join(f'{v:.5f}' for v in (*xyz, *rpy))
    return (f'<collision name="{name}"><pose>{pose}</pose><geometry><cylinder><radius>{r:.5f}</radius><length>'
            f'{length:.5f}</length></cylinder></geometry>{surface(mu)}</collision>')


def mesh_visual(name, uri, colour, pose='0 0 0 0 0 0'):
    return (f'<visual name="{name}"><pose>{pose}</pose><geometry><mesh><uri>{uri}</uri><scale>0.001 0.001 0.001'
            f'</scale></mesh></geometry><material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material>'
            f'</visual>')


def cap(name, d, x, y, yaw, root):
    k = d['body_r'] / 1000, d['head_w'] / 1000, d['head_len'] / 1000, d['length'] / 1000
    r, hw, hl, L = k
    ar, az, aout = d['arm_r'] / 1000, d['arm_z'] / 1000, d['arm_out'] / 1000
    lw, ll, lout = d['lug_w'] / 1000, d['lug_len'] / 1000, d['lug_out'] / 1000
    cols = [col_cyl('body', (0, 0, (L - hl) / 2), r, L - hl, mu=0.5),
            col_box('head', (0, 0, L - hl / 2), (hw, hw, hl), mu=0.5),
            col_cyl('arm', (aout / 2, 0, az), ar, aout, rpy=(0, math.pi / 2, 0), mu=0.5),
            col_box('lug', (-(r - 0.002 + lout) / 2, 0, ll / 2), (lout - r + 0.002, lw, ll), mu=0.5)]
    com, I = mass_props(load_stl(os.path.join(root, 'fuel_parts', 'meshes', name + '.stl')), MASS[name])
    tag = tag_visual(TAG_OF[name], L).replace('<pose>0 0 ', '<pose>0 0 ', 1)
    tag = tag.replace(" 0 0 0</pose>", f" 0 0 {math.pi:.4f}</pose>", 1)   # texture x lies along the box -y: yaw pi puts the tag +x on cap +y (lug on tag +y), checked 12-05 with ra look
    uri = f'file://{root}/fuel_parts/meshes/{name}.stl'
    colour = '0.55 0.57 0.6 1' if name == 'cap_1' else '0.25 0.45 0.85 1'
    return f"""
    <model name="{name}">
      <pose>{x:.4f} {y:.4f} {TABLE_Z + 0.0005:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <inertial><pose>{com[0]:.5f} {com[1]:.5f} {com[2]:.5f} 0 0 0</pose><mass>{MASS[name]}</mass>
          <inertia><ixx>{I[0, 0]:.7f}</ixx><ixy>{I[0, 1]:.7f}</ixy><ixz>{I[0, 2]:.7f}</ixz><iyy>{I[1, 1]:.7f}</iyy>
          <iyz>{I[1, 2]:.7f}</iyz><izz>{I[2, 2]:.7f}</izz></inertia></inertial>
        {''.join(cols)}
        {mesh_visual('v', uri, colour)}{tag}
      </link>
    </model>"""


def ring(prefix, r_in, thick, z0, z1, gap, n=120):
    """Bore wall from z0 to z1 (lock frame, z0 < z1 <= 0) as n boxes, leaving the angular sector gap (deg) open."""
    out, seg = [], 2 * r_in * math.tan(math.pi / n) + 0.0006
    for k in range(n):
        a = (k + 0.5) * 360.0 / n
        if gap[0] < a < gap[1]:
            continue
        rc = r_in + thick / 2
        ar = math.radians(a)
        out.append(col_box(f'{prefix}{k}', (rc * math.cos(ar), rc * math.sin(ar), (z0 + z1) / 2),
                           (thick, seg, z1 - z0), rpy=(0, 0, ar), mu=0.3))
    return out


def lock_collisions(lk, d):
    """Lock in its own frame, then placed in the dock model by the caller's <pose>-wrapped frame."""
    r_in = d['bore_r'] / 1000                    # nearest bore wall from the fitted centre (CAD)
    thick = d['wall_r'] / 1000 - d['bore_r'] / 1000
    g = GROOVE_FROM[lk]
    half = math.degrees(math.asin(KEYWAY_W[lk] / 2 / r_in))          # slot half-angle at the bore
    keyway = (90.0 - half, 90.0 + half)
    cols = ring('k', r_in, thick, -g, 0.0, keyway) + ring('g', r_in, thick, -FLOOR, -g, (GROOVE_FROM_DEG, keyway[1]))
    w = 2 * (d['wall_r'] / 1000 + 0.004)
    cols.append(col_box('floor', (0, 0, -FLOOR - 0.0125), (w, w, 0.025), mu=0.3))
    return cols


def dock(name, d, x, y, yaw, root, h=None):
    """Dock frame D: origin on the table below the port axis at the panel face; +x out of the face (towards the
    robot), +y to the robot's right, +z up. Lock entry at x 0.085."""
    lk = LOCK_OF[name]
    b = dict(BOX, h=BOX['h'] if h is None else h)     # box height per dock (port height varies with it)
    port_z = b['h'] + PORT_ABOVE_BOX
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)     # lock (x right, y up, z out) -> D
    entry = np.array([PORT_FROM_TAG[2], 0.0, port_z])
    cols = []
    for c in lock_collisions(lk, d):                           # re-express each lock-frame box in D
        p0 = c.index('<pose>') + 6
        p1 = c.index('</pose>')
        v = [float(s) for s in c[p0:p1].split()]
        pos = entry + R @ np.array(v[:3])
        rz = v[5]                                              # ring boxes: yaw about the lock z (= D x)
        Rb = R @ np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
        rpy = rpy_of(Rb)
        cols.append(c[:p0] + ' '.join(f'{u:.5f}' for u in (*pos, *rpy)) + c[p1:])
    cols.append(col_box('box', ((b['front'] - b['back']) / 2, 0, b['h'] / 2),
                        (b['front'] + b['back'], 2 * b['half_w'], b['h']), mu=0.6))
    cols.append(col_box('panel', (-0.003, 0, b['h'] + 0.15), (0.006, 2 * b['half_w'], 0.30), mu=0.6))
    tag_id = TAG_OF[name]
    t_y, t_z = -PORT_FROM_TAG[0], port_z - PORT_FROM_TAG[1]
    tag = tag_visual(tag_id, 0.0).replace('<pose>0 0 0.0005 0 0 0</pose>',
                                          f'<pose>0.0005 {t_y:.4f} {t_z:.4f} 0 {math.pi / 2:.4f} 0</pose>', 1)
    lock_rpy = ' '.join(f'{u:.5f}' for u in (*entry, *rpy_of(R)))
    cardboard = '0.72 0.56 0.38 1'
    vis = ''.join(c.replace('<collision name="', '<visual name="v_').replace('</collision>', '</visual>')
                  .replace(surface(0.6), f'<material><ambient>{cardboard}</ambient><diffuse>{cardboard}</diffuse>'
                                         f'</material>') for c in cols[-2:])
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {TABLE_Z:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        {''.join(cols)}{vis}
        {mesh_visual('lock', f'file://{root}/fuel_parts/meshes/{lk}.stl', '0.95 0.95 0.92 1', lock_rpy)}{tag}
      </link>
    </model>"""


def rpy_of(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 0.999999:
        roll, yaw = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def layout(seed):
    """Docks: panel face 0.70-0.75 m out (port entry 0.615-0.665), bearings on both sides (+-10..45 deg), face towards the robot +-15 deg, box height 0.125-0.165 m (port height varies, 12-06).
    Caps: r 0.28-0.40 m, bearing -70..70 deg, >= 20 deg off both dock bearings and 0.15 m apart."""
    rng = random.Random(seed)
    for _ in range(5000):
        side = rng.choice([-1, 1])
        bd = [side * rng.uniform(10, 45), -side * rng.uniform(10, 45)]     # 12-06: wider (was 15-40)
        rd = [rng.uniform(0.70, 0.75) for _ in bd]         # face; entry 0.615-0.665: level tool reach 0.36-0.55 at port
        # height, the 77 % grasp puts the tip 0.1965 m out: pre-insert tool = entry - 0.2465, full depth = entry - 0.131
        # (12-06: entry 0.59 -> pre-insert 0.34 m, unreachable, a whole world lost)
        caps = []
        for _ in range(200):
            if len(caps) == 2:
                break
            r, b = rng.uniform(0.28, 0.40), rng.uniform(-70, 70)
            x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
            if min(abs(b - q) for q in bd) < 20 or any(math.hypot(x - u, y - v) < 0.15 for u, v in caps):
                continue
            caps.append((x, y))
        if len(caps) == 2:
            docks = []
            for b, r in zip(bd, rd):
                br = math.radians(b)
                face_yaw = br + math.pi + math.radians(rng.uniform(-15, 15))   # D +x points back at the robot (was +-10)
                docks.append((r * math.cos(br), r * math.sin(br), face_yaw, rng.uniform(0.125, 0.165)))   # box h
            return caps, docks, rng
    raise RuntimeError('no layout found')


def obs_view(world, entry, out, rate=6):
    """Move the observer camera to a side view of one port (demo videos): looking across the port axis at the stretch
    the cap travels (entry .. 0.25 m out), from the outer side (away from the other dock)."""
    e, o = np.array(entry, float), np.array(out, float)
    target = e + o * 0.10
    side = np.cross(o, [0, 0, 1.0])
    if side[1] * target[1] < 0:                       # the outer side: away from the other dock
        side = -side
    cam = target + side * 0.55 + o * 0.20 + np.array([0, 0, 0.22])
    d = target - cam
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    old = '<pose>0.95 -0.75 0.65 0 0.507 2.285</pose>'
    assert old in world
    world = world.replace(old, f'<pose>{cam[0]:.3f} {cam[1]:.3f} {cam[2]:.3f} 0 {pitch:.3f} {yaw:.3f}</pose>')
    return world.replace('<update_rate>2</update_rate><topic>obs_cam</topic>',
                         f'<update_rate>{rate}</update_rate><topic>obs_cam</topic>')


def shoulder_view(world, rate=10):
    """Observer camera over the robot's shoulder (behind and above the base, looking out over the workspace): the
    external view for imitation-learning data, easy to copy in the lab with a tripod. 10 Hz = the recorder rate."""
    old = '<pose>0.95 -0.75 0.65 0 0.507 2.285</pose>'
    assert old in world
    world = world.replace(old, '<pose>-0.40 0.00 0.80 0 0.69 0</pose>')
    return world.replace('<update_rate>2</update_rate><topic>obs_cam</topic>',
                         f'<update_rate>{rate}</update_rate><topic>obs_cam</topic>')


def make(seed):
    root = models_dir()
    parts = json.load(open(os.path.join(root, 'fuel_parts', 'parts.json')))
    caps, docks, rng = layout(seed)
    models, truth = '', {'seed': seed, 'base_z_above_table': BASE_Z, 'items': {}, 'pairs': PAIRS, 'real_parts': True}
    for name, (x, y) in zip(('cap_1', 'cap_3'), caps):
        yaw = rng.uniform(-math.pi, math.pi)
        models += cap(name, parts[name], x, y, yaw, root)
        truth['items'][name] = {'type': 'cap', 'tag_id': TAG_OF[name], 'x': round(x, 4), 'y': round(y, 4),
                                'yaw': round(yaw, 4)}
    for name, (x, y, yaw, h) in zip(('dock_2', 'dock_4'), docks):
        models += dock(name, parts[LOCK_OF[name]], x, y, yaw, root, h)
        port_z = h + PORT_ABOVE_BOX
        ex, ey = x + PORT_FROM_TAG[2] * math.cos(yaw), y + PORT_FROM_TAG[2] * math.sin(yaw)
        truth['items'][name] = {'type': 'dock', 'tag_id': TAG_OF[name], 'x': round(x, 4), 'y': round(y, 4),
                                'yaw': round(yaw, 4), 'entry': [round(ex, 4), round(ey, 4), round(port_z, 4)],
                                'axis_out': [round(math.cos(yaw), 4), round(math.sin(yaw), 4), 0.0]}
    return WORLD.format(models=models, table_surface=surface(0.8)), truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--obs', help='dock name: observer camera on a side view of its port (demo videos)')
    ap.add_argument('--shoulder', action='store_true', help='observer camera over the robot shoulder, 10 Hz (IL data)')
    ap.add_argument('--look', choices=['plain', 'real'], default='plain',
                    help='real: PBR textures, shadows, lab room, 1280x720 observer (demo videos; visuals only)')
    a = ap.parse_args()
    world, truth = make(a.seed)
    if a.obs:
        d = truth['items'][a.obs]
        world = obs_view(world, d['entry'], d['axis_out'])
    if a.shoulder:
        world = shoulder_view(world)
    if a.look == 'real':
        import look_real
        world = look_real.apply(world).replace('<width>640</width><height>480</height></image>',
                                                '<width>1280</width><height>720</height></image>', 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fh:
        fh.write(world)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as fh:
        json.dump(truth, fh, indent=1)
    print(f'{a.out}: ' + ', '.join(f"{n} ({v['x']:+.2f}, {v['y']:+.2f})" for n, v in truth['items'].items()))


if __name__ == '__main__':
    main()
