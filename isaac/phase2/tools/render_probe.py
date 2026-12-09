"""Which render call leaves physics alone? (rec10b: 3 world.step(render=True) per frame stepped physics twice.)
For each candidate: count physics steps (physics callback), sim time and joint motion across 3 render updates while
the arm is moving, then run the recorder's step lag test with that render method.

    GPU=2 ./run.sh tools/render_probe.py     -> prints one [probe] line per method"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import common

cfg = common.load_cfg('v0_real')
app = common.start_app(cfg, 640, 480)
import carb
import omni.kit.app
import omni.timeline
import omni.usd
import omni.replicator.core as rep
from pxr import UsdPhysics
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
import p2lib
import scene_checks

ctx = omni.usd.get_context(); ctx.open_stage(os.path.join(common.OUT, 'v0_real', 'refuel_scene.usd')); stage = ctx.get_stage()
ee = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == 'end_effector_link' and p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
ann = rep.AnnotatorRegistry.get_annotator('rgb'); ann.attach([rep.create.render_product(ee + '/wrist_cam', (640, 480))])
world = common.make_world(cfg)
art = SingleArticulation(prim_path=cfg['robot']['articulation_root'], name='gen3')
world.reset(); art.initialize()
names = list(art.dof_names); ARM = [names.index(n) for n in cfg['robot']['arm_joints']]
GI = names.index(cfg['robot']['gripper_joint'])
Qr = p2lib.load_real()[0]['qpos']; dt = cfg['physics']['dt']; SUB = 12
count = {'n': 0}
world.add_physics_callback('p2_count', lambda step: count.__setitem__('n', count['n'] + 1))
settings = carb.settings.get_settings(); tl = omni.timeline.get_timeline_interface(); kapp = omni.kit.app.get_app()


def rgb(k='wrist'):
    d = np.asarray(ann.get_data()); return d[:, :, :3]


def m_world_render():
    world.render()


def m_play_sims_off():
    settings.set('/app/player/playSimulations', False); kapp.update(); settings.set('/app/player/playSimulations', True)


def m_timeline_pause():
    tl.pause(); kapp.update(); tl.play()


def m_step_render():                       # the rec10b method, for reference
    world.step(render=True)


for name, fn in [('world.render', m_world_render), ('playSimulations_off+app.update', m_play_sims_off),
                 ('timeline_pause+app.update', m_timeline_pause), ('world.step(render=True)', m_step_render)]:
    res = {'method': name}
    try:
        q = np.zeros(len(names)); q[ARM] = Qr[0, :6]; art.set_joint_positions(q)
        art.apply_action(ArticulationAction(joint_positions=np.r_[Qr[0, :6] + np.radians(20), 0.0], joint_indices=np.r_[ARM, GI]))
        for _ in range(3): world.step(render=False)            # arm now moving toward the target
        n0, t0, q0 = count['n'], world.current_time, np.asarray(art.get_joint_positions()).copy()
        for _ in range(3): fn()
        res.update(physics_steps_in_3_renders=count['n'] - n0, sim_time_advance=round(world.current_time - t0, 6),
                   joint_change_deg=round(float(np.degrees(np.abs(np.asarray(art.get_joint_positions()) - q0).max())), 5))

        def render_frame(fn=fn):
            for _ in range(3): fn()
        n1 = count['n']
        lag, _ = scene_checks.step_lagtest(art, world, names, ARM, GI, rgb, Qr, 40, SUB, render_frame)
        res.update(lag=lag, physics_steps_during_lagtest=count['n'] - n1)
    except Exception as ex:      # keep probing the other methods
        res['error'] = repr(ex)
    print('[probe]', json.dumps(res), flush=True)
print('[probe] done', flush=True)
app.close()
