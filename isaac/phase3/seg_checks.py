"""Phase 3 collider probe for a MOVED dock (import after SimulationApp started). Same rays and 0.5 mm tolerance as
phase 2 scene_checks.collider_probe, but laid out in the episode's dock frame (port entry P, yaw), and compared as the
hit distance along each ray, so a yawed dock is checked too. Run it after world.reset(), arm at the home pose."""
import numpy as np
from scipy.spatial.transform import Rotation as R

FOOT = 0.04012                  # lock_2 foot below the bore axis (phase 1 build_report lock_foot_mm)


def probe3(cfg, P, yaw_deg):
    from omni.physx import get_physx_scene_query_interface
    sq = get_physx_scene_query_interface(); dc = cfg['dock']
    Rd = R.from_euler('z', yaw_deg, degrees=True).as_matrix(); u = Rd[:, 0]
    D = lambda a, b, c: P + Rd @ np.array([a, b, c])        # noqa: E731  dock frame u (into), v (left), w (up)
    zt = cfg['table']['top_z']; wt = -FOOT; down = np.array([0, 0, -1.0])
    rays = {'table_top': (np.array([0.30, 0.50, 0.40]), down, 0.40 - zt, None),
            'box_top': (D(0.04, 0.25, 0.10), down, 0.10 - wt, '/World/dock/box/geom'),
            'box_front': (D(-0.10, 0.25, (zt - P[2] + wt) / 2), u, 0.10 + dc['box']['u'][0], '/World/dock/box/geom'),
            'panel_face': (D(-0.10, 0.20, wt + 0.15), u, 0.10 + dc['panel']['u'], '/World/dock/panel/geom'),
            'lock_floor': (D(-0.10, 0, 0), u, 0.10 + dc['floor_depth'], '/World/dock/lock/mesh'),
            'lock_bore_wall': (D(0.03, 0, 0), down, dc['bore_radius_wall'], '/World/dock/lock/mesh')}
    out = {}
    for k, (o, d, want, coll) in rays.items():
        h = sq.raycast_closest(tuple(map(float, o)), tuple(map(float, d)), 2.0)
        got = float(np.dot(np.array(h['position']) - o, d)) if h.get('hit') else None
        out[k] = {'want_m': round(float(want), 5), 'got_m': None if got is None else round(got, 5),
                  'collider': h.get('collision') if h.get('hit') else None,
                  'ok': bool(got is not None and abs(got - want) < 5e-4 and (coll is None or h.get('collision') == coll))}
    return all(v['ok'] for v in out.values()), out
