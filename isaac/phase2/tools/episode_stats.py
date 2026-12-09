#!/usr/bin/env python3
"""Phase 2 episode report: success / reject table (C3, C4, C10), per-step joint distance to real_team_001 (C8),
per-step joint-step histograms sim vs real (C7), joint-trajectory overlay plot.

    python3 tools/episode_stats.py EPISODES_DIR [--real REAL_DIR] [--out DIR]
-> DIR/episode_stats.json, episode_table.md, joint_overlay.png, joint_step_hist.png"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('episodes')
ap.add_argument('--real', default=os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set'))
ap.add_argument('--out', default=None)
a = ap.parse_args()
out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.episodes.rstrip('/'))), 'report')
os.makedirs(out, exist_ok=True)
R_, Rm = p2lib.load_real(a.real); Qr = R_['qpos']
eps = []
for mf in sorted(glob.glob(os.path.join(a.episodes, '*', 'meta.json'))):
    d = os.path.dirname(mf); m = json.load(open(mf)); z = np.load(os.path.join(d, 'data.npz'))
    eps.append((d, m, {k: z[k] for k in z.files}))


def step_windows(meta):
    """[(name, start frame, end frame)] from labels.steps durations (frames = seconds x 10, cumulative)."""
    out, k = [], 0
    for st in meta['labels']['steps']:
        n = int(round(st[2] * 10))
        if st[0] == 'open_gripper':
            n = 1
        out.append((st[0], k, k + n)); k += n
    return out


rows, per_step_dist, steps_sim = [], {}, {}
for d, m, z in eps:
    L = m['labels']; s = L['sim']
    rows.append({'episode': os.path.basename(d), 'frames': m['frames'], 'success': L['success'],
                 'failed_step': L['failed_step'], 'rejected': s['rejected'], 'reasons': s['reject_reasons'],
                 'push_N': s['push_force_peak_N'], 'push_tick_mean_N': s['push_force_peak_tick_mean_N'],
                 'drive_est_N': s['drive_torque_force_peak_N'], 'slip_mm': s['slip_mm'], 'slip_carry_mm': s.get('slip_carry_mm'),
                 'face_mm': s['tip_off_axis_at_face_mm'], 'align': s['align'], 'depth_mm': s['depth_mm'],
                 'turn_deg': s['turn_deg'], 'after_release_mm': s['after_release_depth_mm'],
                 'inhand_sampled_mm': s['inhand_sampled_capframe_mm'],
                 'inhand_after_pick': s['inhand_after_pick_vs_nominal_capframe_mm_deg'], 'seed': s['seed'],
                 'gate': s.get('keying_gate'), 'est_bias': s.get('est_bias'), 'drift': s.get('inhand_drift') or {},
                 'robot_contact': s.get('robot_contact_outside_fingers'), 'table_close_N': s.get('table_force_close_N')})
    for name, a0, b0 in step_windows(m):
        ra = [r for r in p2lib.REAL_STEPS if r[0] == name]
        if not ra or b0 > len(z['qpos']):
            continue
        _, ra0, rb0 = ra[0]
        n = min(b0 - a0, rb0 - ra0)        # same number of frames from the step start
        dist = np.degrees(np.abs(z['qpos'][a0:a0 + n, :6] - Qr[ra0:ra0 + n, :6]))
        per_step_dist.setdefault(name, []).append([float(dist.mean()), float(dist.max())])
        steps_sim.setdefault(name, []).append(np.degrees(np.abs(np.diff(z['qpos'][a0:b0, :6], axis=0))).max(1))
ok = [r for r in rows if r['success']]
summary = {'episodes': len(rows), 'success': len(ok), 'rejected': sum(r['rejected'] for r in rows),
           'failed': [(r['episode'], r['failed_step']) for r in rows if r['failed_step']],
           'push_N_max_over_episodes': max([r['push_N'] for r in rows] or [0]),
           'slip_mm_max_over_episodes': max([r['slip_mm'] for r in rows] or [0])}
c8 = {k: {'mean_deg': round(float(np.mean([v[0] for v in vs])), 2), 'max_deg': round(float(np.max([v[1] for v in vs])), 2)}
      for k, vs in per_step_dist.items()}
c7 = {}
for name, a0, b0 in p2lib.REAL_STEPS:
    rs = np.degrees(np.abs(np.diff(Qr[a0:b0, :6], axis=0))).max(1)
    ss = np.concatenate(steps_sim.get(name, [np.zeros(1)]))
    c7[name] = {'real_p50_p95_max_deg': np.percentile(rs, [50, 95, 100]).round(3).tolist(),
                'sim_p50_p95_max_deg': np.percentile(ss, [50, 95, 100]).round(3).tolist(),
                'real_still_frac': round(float((rs < 0.0573).mean()), 3), 'sim_still_frac': round(float((ss < 0.0573).mean()), 3)}
json.dump({'summary': summary, 'episodes': rows, 'C8_joint_distance_to_real_per_step': c8,
           'C7_joint_step_per_frame_deg': c7}, open(os.path.join(out, 'episode_stats.json'), 'w'), indent=1)
def drift_txt(d):
    return ' / '.join(f"{v['grasp_point_mm']:.2f}, {v['rotation_deg']:.2f} ({v['tip_equiv_mm']:.1f})" if v else '-'
                      for v in (d.get('close_to_gate'), d.get('carry'), d.get('insert_lock')))


with open(os.path.join(out, 'episode_table.md'), 'w') as f:
    f.write('| episode | seed | success | failed step | reject reasons | push N (true contact) | drive-torque est N | '
            'in-hand close->gate / carry / insert+lock: grasp-point mm, deg (tip mm) | robot contact outside fingers N (link) | table N at close | '
            'tip off axis at face mm | align TRUE mm / deg (estimate) | keying gate TRUE mm | depth mm | turn deg | after release mm | in-hand sampled (y, z) mm | '
            'in-hand after pick vs nominal (x y z mm) |\n|' + '---|' * 18 + '\n')
    for r in rows:
        al = r['align'] or {}
        ih = r['inhand_after_pick'] or [None] * 3
        f.write(f"| {r['episode']} | {r['seed']} | {r['success']} | {r['failed_step'] or '-'} | {'; '.join(r['reasons']) or '-'} | "
                f"{r['push_N']} | {r['drive_est_N']} | {drift_txt(r['drift'])} | {(r['robot_contact'] or {}).get('max_N')} ({(r['robot_contact'] or {}).get('link')}) | {r['table_close_N']} | {r['face_mm']} | {al.get('true_lat_mm')} / {al.get('true_ang_deg')} ({al.get('est_lat_mm')} / {al.get('est_ang_deg')}) | {(r['gate'] or {}).get('true', {}).get('lat_mm')} | "
                f"{r['depth_mm']} | {r['turn_deg']} | {r['after_release_mm']} | {r['inhand_sampled_mm'][1:]} | "
                f"{[round(v, 1) for v in ih[:3]] if ih[0] is not None else '-'} |\n")
    f.write('\nC8 joint distance to real_team_001 per step (deg, mean / max over joints and frames, all episodes):\n\n')
    f.write('| step | mean | max |\n|---|---|---|\n' + ''.join(f'| {k} | {v["mean_deg"]} | {v["max_deg"]} |\n' for k, v in c8.items()))
    f.write('\nC7 per-frame joint step (max over joints, deg): p50 / p95 / max, and still fraction (< 0.057 deg/frame):\n\n')
    f.write('| step | real | sim | real still | sim still |\n|---|---|---|---|---|\n')
    f.write(''.join(f'| {k} | {v["real_p50_p95_max_deg"]} | {v["sim_p50_p95_max_deg"]} | {v["real_still_frac"]} | {v["sim_still_frac"]} |\n'
                    for k, v in c7.items()))
print(json.dumps(summary, indent=1))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(7, 1, figsize=(13, 15), sharex=True)
lab = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6', 'gripper (rad)']
for i in range(7):
    y = Qr[:, i] if i == 6 else np.degrees(Qr[:, i])
    ax[i].plot(R_['t'], y, color='black', lw=2.2, label='real_team_001')
    for j, (d, m, z) in enumerate(eps):
        y = z['qpos'][:, i] if i == 6 else np.degrees(z['qpos'][:, i])
        ax[i].plot(z['t'], y, lw=0.9, alpha=0.75, color='tab:green' if m['labels']['success'] else 'tab:red',
                   label=('sim success' if m['labels']['success'] else 'sim fail/reject') if j < 2 else None)
    ax[i].set_ylabel(lab[i] + ('' if i == 6 else ' (deg)'))
    for _, a0, _ in p2lib.REAL_STEPS:
        ax[i].axvline(a0 / 10, color='grey', lw=0.4)
ax[0].legend(loc='upper right', fontsize=8)
for name, a0, b0 in p2lib.REAL_STEPS:
    ax[0].text((a0 + b0) / 20, ax[0].get_ylim()[1], name, fontsize=7, ha='center', va='bottom', rotation=30)
ax[-1].set_xlabel('t (s since episode start; sim time for sim)')
fig.suptitle(f'Joint trajectories: real_team_001 (black) vs {len(eps)} Isaac phase 2 episodes', y=0.995)
fig.tight_layout(); fig.savefig(os.path.join(out, 'joint_overlay.png'), dpi=110)
fig, ax = plt.subplots(3, 5, figsize=(16, 8)); ax = ax.ravel()
for k, (name, a0, b0) in enumerate(p2lib.REAL_STEPS):
    rs = np.degrees(np.abs(np.diff(Qr[a0:b0, :6], axis=0))).max(1)
    ss = np.concatenate(steps_sim.get(name, [np.zeros(1)]))
    bins = np.linspace(0, max(rs.max(), ss.max(), 1e-3), 30)
    ax[k].hist(rs, bins, alpha=0.6, density=True, label='real', color='black')
    ax[k].hist(ss, bins, alpha=0.5, density=True, label='sim', color='tab:green')
    ax[k].set_title(name, fontsize=9); ax[k].set_xlabel('deg / frame', fontsize=7)
ax[0].legend(fontsize=7)
for k in range(len(p2lib.REAL_STEPS), len(ax)):
    ax[k].axis('off')
fig.suptitle('C7: per-frame joint step (max over 6 joints), real vs sim, per step'); fig.tight_layout()
fig.savefig(os.path.join(out, 'joint_step_hist.png'), dpi=100)
print('->', out)
