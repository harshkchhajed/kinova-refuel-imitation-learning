"""Phase 2 review conditions on a folder of segment episodes (no Isaac):

    python3 tools/gate_report.py EPISODES_DIR [--json OUT]
Per episode: success, reasons, start error, expert draws (speed, deadband), wall contact, keying gate, force peaks per
step (axial / lateral), close centring and lift slip, post-release turn and pull, idle share. Totals against the
condition: >= 16 of 20 pass, >= 6 with wall contact, no force over 25 N in any step."""
import argparse, glob, json, os  # noqa: E401

ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--json'); a = ap.parse_args()
rows = []
for m in sorted(glob.glob(os.path.join(a.dir, '*', 'meta.json'))):
    d = json.load(open(m)); L = d['labels']; S = L['sim']; ph = S['rand']['phys']; pr = S.get('post_release') or {}
    wc = S.get('wall_contact') or {}; fp = S.get('force_peaks_per_step_N') or {}
    fmax = max([max(v['axial_abs'], v['lateral']) for v in fp.values()] or [0])
    rows.append({'ep': d['name'], 'success': L['success'], 'reasons': S['reject_reasons'], 'failed_step': L['failed_step'],
                 'frames': d['frames'], 'kept': S['train']['kept'], 'idle_share': S['train']['idle_share_kept'],
                 'start_lat_mm': (S.get('start_true') or {}).get('lat_mm'), 'speed_mm_s': ph['expert']['speed_mm_s'],
                 'deadband_mm': ph['expert']['deadband_mm'], 'wall_contact_ticks': wc.get('ticks', 0),
                 'wall_first_depth_mm': wc.get('first_depth_mm'), 'wall_max_lat_N': wc.get('max_lock_lateral_N'),
                 'corrected_after_contact': wc.get('corrected'), 'keying_first': (S.get('keying_gate') or {}).get('first'),
                 'keying_failures': (S.get('keying_gate') or {}).get('failures'), 'force_max_N': round(fmax, 2),
                 'force_peaks': fp, 'close_centring': S['inhand_drift'].get('close_centring'), 'lift_slip': S['inhand_drift'].get('lift_slip'),
                 'insert_lock_drift': S['inhand_drift'].get('insert_lock'), 'turn_lock_end': S.get('turn_deg'),
                 'turn_after_release': pr.get('turn_after_release_deg'), 'pull': {k: (pr.get('pull') or {}).get(k) for k in ('moved_out_mm', 'depth_after_mm', 'motion_last_0p5s_mm')},
                 'tags': {k: (v if isinstance(v, bool) else v.get('mode')) for k, v in ((S['rand']['look'] or {}).get('tags') or {}).items()}})
n = len(rows); ok = sum(r['success'] for r in rows); wall = sum(r['wall_contact_ticks'] > 0 for r in rows)
over = [r['ep'] for r in rows if r['force_max_N'] > 25]
print(f'{n} episodes: {ok} pass, {wall} with wall contact, force > 25 N in {len(over)} {over}')
print('| ep | ok | start lat mm | v mm/s | deadband | wall ticks (1st depth, max N) | key | F max N | turn end/after | pull out mm | idle | reasons |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    print(f"| {r['ep']} | {r['success']} | {r['start_lat_mm']} | {r['speed_mm_s']} | {r['deadband_mm']} | {r['wall_contact_ticks']} "
          f"({r['wall_first_depth_mm']}, {r['wall_max_lat_N']}) | {(r['keying_first'] or {}).get('lat_mm')} mm / {r['keying_failures']} fail | "
          f"{r['force_max_N']} | {r['turn_lock_end']} / {r['turn_after_release']} | {r['pull']['moved_out_mm']} | {r['idle_share']} | "
          f"{'; '.join(r['reasons']) or r['failed_step'] or '-'} |")
if a.json:
    json.dump({'n': n, 'pass': ok, 'wall_contact': wall, 'force_over_25': over, 'rows': rows}, open(a.json, 'w'), indent=1)
