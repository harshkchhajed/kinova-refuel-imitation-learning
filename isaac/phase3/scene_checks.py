"""Scene checks for phase 2 (import only after SimulationApp started): C1 collider state vs the built USD, and
PhysX raycast probes of the table, box, panel and lock colliders after every world.reset()."""
import json

import numpy as np
from pxr import Usd, UsdPhysics

import p2lib

MUST_COLLIDE = ['/World/table/geom', '/World/dock/box/geom', '/World/dock/panel/geom', '/World/dock/lock/mesh',
                '/World/cap/collision']


def colliders(st):
    """C1: {prim path: collisionEnabled} for every collider (instance proxies included)."""
    out = {}
    for p in st.Traverse(Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            v = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            out[str(p.GetPath())] = True if v is None else bool(v)
    return out


def colliders_ok(stage, COLL_REF):
    live = colliders(stage)
    bad = [p for p in set(COLL_REF) | set(live) if COLL_REF.get(p) != live.get(p)]
    bad += [p for p in MUST_COLLIDE if not live.get(p)]
    return (not bad), sorted(set(bad))[:10], len(live)


def collider_probe(cfg):
    """Reset check (PLAYBOOK 7c: scaled physics bodies misbehaved after repeated world.reset()). The table, box and
    panel are Cubes with a scale op: raycast their PhysX shapes and compare the hits with the cfg geometry."""
    from omni.physx import get_physx_scene_query_interface
    sq = get_physx_scene_query_interface(); Pp, Ud = p2lib.port_frame(cfg)
    foot = 0.04012; box_top = Pp[2] - foot; zt = cfg['table']['top_z']; y = Pp[1] + 0.25
    rays = {'table_top': ((0.30, 0.50, 0.40), (0, 0, -1), 2, zt),
            'box_top': ((Pp[0] + 0.04, y, 0.40), (0, 0, -1), 2, box_top),
            'box_front': ((Pp[0] - 0.10, y, (zt + box_top) / 2), (1, 0, 0), 0, Pp[0] + cfg['dock']['box']['u'][0]),
            'panel_face': ((Pp[0] - 0.10, y - 0.05, box_top + 0.15), (1, 0, 0), 0, Pp[0] + cfg['dock']['panel']['u']),
            # lock: down the bore axis onto the floor (60 mm), and from the axis 30 mm deep down onto the bore wall
            'lock_floor': (tuple(Pp - 0.10 * Ud), tuple(Ud), 0, Pp[0] + cfg['dock']['floor_depth'] * Ud[0]),
            'lock_bore_wall': (tuple(Pp + 0.03 * Ud), (0, 0, -1), 2, Pp[2] - cfg['dock']['bore_radius_wall'])}
    tol = {'lock_bore_wall': 5e-4, 'lock_floor': 5e-4}
    out = {}
    for k, (o, d, ax, want) in rays.items():
        h = sq.raycast_closest(o, d, 2.0)
        got = float(h['position'][ax]) if h.get('hit') else None
        out[k] = {'want_m': round(float(want), 5), 'got_m': None if got is None else round(got, 5),
                  'collider': h.get('collision') if h.get('hit') else None,
                  'ok': bool(got is not None and abs(got - want) < tol.get(k, 5e-4)
                             and (not k.startswith('lock') or h.get('collision') == '/World/dock/lock/mesh'))}
    return all(v['ok'] for v in out.values()), out


def step_lagtest(art, world, names, ARM, GI, rgb, Qr, warmup, SUB, render_frame, k=3, n=8):
    """Sharp lag test with the recorder's own frame procedure: hold still, step joint_1 by +10 deg (teleport) before the
    physics of frame k, and find the first recorded frame whose wrist image changes. Returns the lag in frames
    (0 = the image at frame k shows the state at frame k)."""
    from isaacsim.core.utils.types import ArticulationAction

    def hold(q6):
        q = np.zeros(len(names)); q[ARM] = q6; art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(names)))
        art.apply_action(ArticulationAction(joint_positions=np.r_[q6, 0.0], joint_indices=np.r_[ARM, GI]))
    q6 = Qr[0, :6].copy(); hold(q6)
    for _ in range(SUB): world.step(render=False)       # a teleport reaches the renderer only through a physics step
    for _ in range(warmup): render_frame()
    imgs, t = [], []
    for f in range(n):
        if f == k:
            q6 = q6.copy(); q6[0] += np.radians(10.0); hold(q6)
        for _ in range(SUB): world.step(render=False)
        render_frame(); imgs.append(rgb('wrist').astype(float)); t.append(world.current_time)
    d = [float(np.abs(imgs[i] - imgs[i - 1]).mean()) for i in range(1, n)]
    first = next((i for i in range(1, n) if d[i - 1] > 5.0), None)
    lag = None if first is None else first - k
    print('[lagtest] step at frame %d, image change per frame %s, first changed frame %s -> lag %s; sim dt per frame %s'
          % (k, [round(x, 2) for x in d], first, lag, [round(b - a, 6) for a, b in zip(t[:-1], t[1:])]), flush=True)
    return lag, [b - a for a, b in zip(t[:-1], t[1:])]
