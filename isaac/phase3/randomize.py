"""Phase 3 per-episode randomization: SAMPLING only (numpy, no Isaac; look_apply.py puts the values on the stage).

Ranges = independent review overall review 12-08, section 3 table. Every axis is drawn independently from the episode seed; the
values go to labels.sim.rand verbatim. Two independent streams:
  phys (seed): dock pose, in-hand pose, start error at the standoff  -> changes the physics trajectory
  look (seed, look_id): light, materials, cap colour, tags, wrist camera, clutter -> images only (the split method
  renders one physics trajectory under several looks; live recording uses look_id 0)
Modes: train (everything random), zero (phase 2 nominal: no start error, nominal in-hand, nominal look; debugging),
and the held-out evaluation sets (review G3): nominal (nominal look + dock, start error and in-hand sampled),
notag (nominal + every tag removed), heldout_look (look drawn from the held-out textures, never used in train),
shifted (nominal + an extra SHIFT_MM lateral start shift in a random direction, on top of the sampled start error)."""
import colorsys

import numpy as np

MODES = ('train', 'zero', 'nominal', 'notag', 'heldout_look', 'shifted')
N_TEX, HELDOUT_TEX = 24, (20, 21, 22, 23)      # assets/tex3/tex3_NN.png (tools/make_tex3.py); 20-23 never in train
TAG_IDS = list(range(0, 20))                     # assets/aruco_4x4_50_idN.png (0-4 phase 1, 5-19 tools/make_tex3.py)
REAL_TAG = {'dock': 2, 'cap': 1}
SURFACES = ('table', 'box', 'panel', 'walls', 'floor', 'props')
SHIFT_MM = 3.0
NOMINAL_PHYSICS = {'cap_mass_kg': 0.1, 'cap_friction_scale': 1.0, 'lock_friction_scale': 1.0, 'finger_friction_scale': 1.0,
                   'gripper_effort_Nm': 2.0, 'seg_effort_scale': 0.3}
# tags per draw, each tag independently: 34 % real, 33 % none, 33 % random (owner 12-08: dock tag off >= 30 %,
# random >= 30 %, real <= 40 %, with margin for sampling noise: 0.4/0.3/0.3 gave 28 % none over 2000 draws; the no-tag
# held-out set stays a separate eval)
TAG_P_REAL, TAG_P_NONE = 0.34, 0.33
BLUE_HSV = colorsys.rgb_to_hsv(0.06, 0.40, 0.72)  # [REAL] cap 1 head (scene_cfg cap.head_look): hue 209 deg


def u(r, a, b):
    return round(float(r.uniform(a, b)), 4)


def logu(r, a, b):
    return round(float(np.exp(r.uniform(np.log(a), np.log(b)))), 4)


def sample_phys(seed, mode):
    r = np.random.default_rng([int(seed), 1])
    # dock yaw -10..+6 deg, not +-10: above ~+6 deg the start needs joint_4 past its -149 deg limit on the real arm
    # branch (dev2 seed 8; offline sweep of 300 draws: 32 of 68 draws above +6 deg out of reach, none below)
    ph = {'dock': {'dx_mm': u(r, -30, 30), 'dy_mm': u(r, -30, 30), 'dz_mm': u(r, -10, 10), 'dyaw_deg': u(r, -10, 6)},
          # review: along pad -16..0 mm, toward palm up to the geometric limit (the expert raises the grasp for 2 mm
          # fingertip clearance, phase 2 --tip_clearance_mm), yaw +-3 deg about the cap axis
          'inhand': {'along_pad_y_mm': u(r, -16, 0), 'toward_palm_z_mm': u(r, 0, 16), 'yaw_deg': u(r, -3, 3)},
          # start error of the cap at the standoff, port frame (x into the dock, y = z_world x x, z up), about the tip
          'start': {'lat_y_mm': u(r, -6, 6), 'lat_z_mm': u(r, -6, 6), 'axial_mm': u(r, -10, 10),
                    'tilt_deg': u(r, -2, 2), 'tilt_dir_deg': u(r, 0, 360), 'roll_deg': u(r, -3, 3)},
          'est_bias_seed': int(r.integers(0, 2 ** 31)),
          # segment expert (phase 2 review must-fix 4): push speed 2-5 mm/s, lateral deadband 0.5-4 mm (above the
          # 2.3 mm radial clearance the cap meets the fillet / wall, then the expert corrects)
          'expert': {'speed_mm_s': u(r, 2, 5), 'deadband_mm': u(r, 0.5, 4.0)},
          # physics (owner 12-08): conservative ranges around the [ASSUMED] scene_cfg values; compliance stand-in =
          # the arm effort-cap scale of the segment controller (nominal 0.3)
          'physics': {'cap_mass_kg': u(r, 0.08, 0.12), 'cap_friction_scale': u(r, 0.8, 1.2),
                      'lock_friction_scale': u(r, 0.8, 1.2), 'finger_friction_scale': u(r, 0.8, 1.1),
                      'gripper_effort_Nm': u(r, 1.5, 2.5), 'seg_effort_scale': u(r, 0.25, 0.35)}}
    if mode != 'train':
        ph['dock'] = {k: 0.0 for k in ph['dock']}
        ph['physics'] = dict(NOMINAL_PHYSICS)
    if mode == 'zero':
        ph['inhand'] = {k: 0.0 for k in ph['inhand']}; ph['start'] = {k: 0.0 for k in ph['start']}
    if mode == 'shifted':
        a = float(r.uniform(0, 2 * np.pi))
        ph['start']['lat_y_mm'] = round(ph['start']['lat_y_mm'] + SHIFT_MM * np.cos(a), 4)
        ph['start']['lat_z_mm'] = round(ph['start']['lat_z_mm'] + SHIFT_MM * np.sin(a), 4)
        ph['start']['extra_shift'] = {'mm': SHIFT_MM, 'dir_deg': round(float(np.degrees(a)), 2)}
    ph['mode'] = mode
    return ph


def _rgb(r, vmin=0.05, vmax=0.95):
    return [u(r, vmin, vmax) for _ in range(3)]


def _surface(r, textures, p_tex=0.6):
    if r.random() < p_tex:
        tint = [u(r, 0.6, 1.0) for _ in range(3)]
        return {'tex': int(r.choice(textures)), 'tint': tint, 'repeat': u(r, 1.0, 5.0), 'rough': u(r, 0.2, 0.95)}
    return {'tex': None, 'tint': _rgb(r), 'repeat': 1.0, 'rough': u(r, 0.2, 0.95)}


def _tag(r, which):
    x = r.random()
    if x < TAG_P_REAL:
        return {'mode': 'real', 'id': REAL_TAG[which], 'scale': 1.0, 'shift_mm': [0.0, 0.0]}
    if x < TAG_P_REAL + TAG_P_NONE:
        return {'mode': 'none'}
    ids = [i for i in TAG_IDS if i != REAL_TAG[which]]
    if which == 'cap':           # the paper square already overhangs the 42 mm head: smaller only, centred
        return {'mode': 'random', 'id': int(r.choice(ids)), 'scale': u(r, 0.7, 1.0), 'shift_mm': [0.0, 0.0]}
    return {'mode': 'random', 'id': int(r.choice(ids)), 'scale': u(r, 0.7, 1.3), 'shift_mm': [u(r, -30, 30), u(r, -30, 30)]}


def sample_look(seed, mode, look_id=0):
    """None = the nominal v0_real look (scene as built, real tags, no camera noise, no clutter)."""
    if mode in ('zero', 'nominal', 'notag', 'shifted'):
        lk = None
        if mode == 'notag':
            lk = {'nominal': True, 'tags': {'dock': {'mode': 'none'}, 'cap': {'mode': 'none'}}}
        return lk
    r = np.random.default_rng([int(seed), 2, int(look_id)])
    tex = list(HELDOUT_TEX) if mode == 'heldout_look' else [i for i in range(N_TEX) if i not in HELDOUT_TEX]
    light = {'exposure_ev': u(r, -0.5, 0.5),
             'dome': {'scale': logu(r, 0.4, 2.5), 'kelvin': u(r, 3000, 6500)},
             # key = rect light aimed at the dock area from a random direction on the upper hemisphere
             'key': {'scale': logu(r, 0.4, 2.5), 'kelvin': u(r, 3000, 6500), 'az_deg': u(r, 0, 360),
                     'el_deg': u(r, 25, 85), 'dist_m': u(r, 1.2, 2.0)},
             'extra': []}
    for _ in range(int(r.integers(0, 3))):        # 1-3 lights besides the dome: key + 0-2 sphere lights
        light['extra'].append({'scale': logu(r, 0.4, 2.5), 'kelvin': u(r, 3000, 6500), 'az_deg': u(r, 0, 360),
                               'el_deg': u(r, 15, 80), 'dist_m': u(r, 0.8, 2.0), 'radius_m': u(r, 0.05, 0.2)})
    mats = {s: _surface(r, tex, 0.0 if s in ('walls', 'props') else 0.6) for s in SURFACES}
    if r.random() < 0.8:          # review: cap head blue within +-15 deg hue in 80 % (the payload check wants blue)
        hue = (BLUE_HSV[0] * 360 + r.uniform(-15, 15)) % 360; blue = True
    else:
        hue = r.uniform(0, 360); blue = False
    sat, val = BLUE_HSV[1] * r.uniform(0.75, 1.1), BLUE_HSV[2] * r.uniform(0.7, 1.25)
    head = [round(float(c), 4) for c in colorsys.hsv_to_rgb(hue / 360, min(sat, 1.0), min(val, 1.0))]
    g = r.uniform(0.40, 0.65)
    cap = {'head_rgb': head, 'head_hue_deg': round(float(hue), 2), 'head_blue_band': blue,
           'body_rgb': [round(float(g + r.uniform(-0.03, 0.03)), 4) for _ in range(3)]}
    tags = {'dock': _tag(r, 'dock'), 'cap': _tag(r, 'cap'), 'buzzer_on': bool(r.random() < 0.5)}
    cam = {'he_rot_deg': [u(r, -2, 2) for _ in range(3)], 'he_t_mm': [u(r, -10, 10) for _ in range(3)],
           'fx_scale': u(r, 0.95, 1.05), 'cy_px': u(r, -8, 8), 'delay_frames': int(r.integers(0, 3)),
           'noise_sigma': u(r, 2, 6), 'jpeg_q': int(r.integers(70, 96))}
    clutter = []
    for _ in range(int(r.integers(0, 4))):        # 0-3 boxes, visual only, outside the hand / cap path
        if r.random() < 0.6:
            clutter.append({'zone': 'table', 'x': u(r, 0.22, 0.55), 'y': u(r, -0.50, 0.15),
                            'size': [u(r, 0.03, 0.10), u(r, 0.03, 0.10), u(r, 0.02, 0.10)], 'yaw_deg': u(r, 0, 90),
                            'rgb': _rgb(r)})
        else:                     # on the dock box beside the lock (dock frame u, v), moves with the dock
            clutter.append({'zone': 'box_top', 'u': u(r, 0.02, 0.10), 'v': round(float(r.choice([-1, 1]) * r.uniform(0.10, 0.22)), 4),
                            'size': [u(r, 0.02, 0.06), u(r, 0.02, 0.06), u(r, 0.02, 0.06)], 'yaw_deg': u(r, 0, 90),
                            'rgb': _rgb(r)})
    return {'nominal': False, 'look_id': int(look_id), 'light': light, 'materials': mats, 'cap': cap, 'tags': tags,
            'camera': cam, 'clutter': clutter}


def sample(seed, mode='train', look_id=0):
    assert mode in MODES, mode
    return {'seed': int(seed), 'mode': mode, 'phys': sample_phys(seed, mode), 'look': sample_look(seed, mode, look_id)}


if __name__ == '__main__':
    import json, sys
    print(json.dumps(sample(int(sys.argv[1]) if len(sys.argv) > 1 else 0, *(sys.argv[2:3] or ['train'])), indent=1))
