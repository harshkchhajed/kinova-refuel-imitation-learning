"""Phase 1: build the refuel scene USD (hardware-parity replica of the lab, v0_real) or a config-override version.

    ./run.sh build_scene.py [--version v0_real|v1_lighting|...]   -> out/<version>/refuel_scene.usd

Everything is placed in the robot base_link frame (= /World). All numbers come from scene_cfg.yaml (+ the
version override in versions/<version>.yaml): see the provenance comments there."""
import argparse, json, os
import numpy as np
import common

ap = argparse.ArgumentParser()
ap.add_argument('--version', default='v0_real')
ap.add_argument('--seed', type=int, default=0)   # Phase 1 is deterministic; later phases sample from it
args = ap.parse_args()
cfg = common.load_cfg(args.version)
cfg['seed'] = args.seed; common.seed_everything(args.seed)
app = common.start_app(cfg)

import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation as R

ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
F = Sdf.ValueTypeNames
report = {'version': args.version, 'cfg_sha256': cfg['cfg_sha256'], 'seed': args.seed}


# ------------------------------------------------------------------ helpers
def set_pose(prim, T):
    """4x4 numpy pose -> single xformOp:transform (row-vector convention in Gf)."""
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(Gf.Matrix4d(*T.T.ravel().tolist()))


def pose(R3=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4); T[:3, :3] = R3; T[:3, 3] = t; return T


def look(name, spec):
    """UsdPreviewSurface material from {color, roughness, metallic, texture}."""
    path = f'/World/Looks/{name}'
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f'{path}/Shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('roughness', F.Float).Set(float(spec.get('roughness', 0.6)))
    sh.CreateInput('metallic', F.Float).Set(float(spec.get('metallic', 0.0)))
    if spec.get('texture'):
        st = UsdShade.Shader.Define(stage, f'{path}/st')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname', F.Token).Set('st')
        tx = UsdShade.Shader.Define(stage, f'{path}/tex')
        tx.CreateIdAttr('UsdUVTexture')
        tx.CreateInput('file', F.Asset).Set(os.path.join(common.HERE, cfg['paths']['tag_dir'], spec['texture']))
        tx.CreateInput('st', F.Float2).ConnectToSource(st.ConnectableAPI(), 'result')
        tx.CreateInput('wrapS', F.Token).Set(spec.get('wrap', 'clamp'))
        tx.CreateInput('wrapT', F.Token).Set(spec.get('wrap', 'clamp'))
        tx.CreateInput('sourceColorSpace', F.Token).Set('sRGB')
        sh.CreateInput('diffuseColor', F.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    else:
        sh.CreateInput('diffuseColor', F.Color3f).Set(Gf.Vec3f(*spec['color']))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return m


def bind(prim, mat, purpose=None):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(mat)


def phys_mat(name, fr, restitution=0.0, combine=None):
    m = UsdShade.Material.Define(stage, f'/World/PhysicsMaterials/{name}')
    pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    pm.CreateStaticFrictionAttr(float(fr[0])); pm.CreateDynamicFrictionAttr(float(fr[1]))
    pm.CreateRestitutionAttr(float(restitution))
    if combine:   # 'max': the pad friction wins against the low PLA friction of the cap
        PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return m


def box(path, lo, hi, spec, collide=True, T=None, pmat=None):
    """Axis-aligned box lo..hi in its own frame T (default world)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    xf = UsdGeom.Xform.Define(stage, path)
    set_pose(xf.GetPrim(), (T if T is not None else np.eye(4)) @ pose(t=(lo + hi) / 2))
    c = UsdGeom.Cube.Define(stage, f'{path}/geom')
    c.CreateSizeAttr(1.0)
    UsdGeom.Xformable(c).AddScaleOp().Set(Gf.Vec3f(*(hi - lo).tolist()))
    bind(c.GetPrim(), look(path.strip('/').replace('/', '_'), spec))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        if pmat is not None:
            bind(c.GetPrim(), pmat, 'physics')
    return xf


def read_obj(path):
    """OBJ in mm -> metres. Relative paths are inside phase1/ (welded meshes in assets/meshes)."""
    path = path if os.path.isabs(path) else os.path.join(common.HERE, path)
    v, f = [], []
    for line in open(path):
        if line.startswith('v '):
            v.append([float(x) * 0.001 for x in line.split()[1:4]])
        elif line.startswith('f '):
            f.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f)


def mesh(path, v, f, spec=None, purpose=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(f.ravel().tolist()))
    m.CreateSubdivisionSchemeAttr('none')
    lo, hi = v.min(0), v.max(0)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    if spec is not None:
        bind(m.GetPrim(), look(path.strip('/').replace('/', '_'), spec))
    if purpose:
        m.CreatePurposeAttr(purpose)
    return m


def tag_quad(path, T, black, tex, black_frac):
    """Textured ArUco plane: tag frame T (x right, y up in the printed image, z out of the face)."""
    h = black / black_frac / 2
    v = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-h, -h, 0), Gf.Vec3f(h, h, 0)]))
    m.CreateSubdivisionSchemeAttr('none')
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', F.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    set_pose(m.GetPrim(), T)
    bind(m.GetPrim(), look(path.strip('/').replace('/', '_'), {'texture': tex, 'roughness': 0.7}))
    return m


def Rz(deg):
    return R.from_euler('z', deg, degrees=True).as_matrix()


# ------------------------------------------------------------------ physics scene
pc = cfg['physics']
scene = UsdPhysics.Scene.Define(stage, '/World/physicsScene')
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(abs(pc['gravity']))
ps = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
ps.CreateTimeStepsPerSecondAttr(int(round(1.0 / pc['dt'])))
ps.CreateSolverTypeAttr(pc['solver'])
ps.CreateEnableGPUDynamicsAttr(bool(pc.get('gpu_dynamics', False)))
ps.CreateBroadphaseTypeAttr('GPU' if pc.get('gpu_dynamics') else 'MBP')
ps.CreateEnableCCDAttr(bool(pc['enable_ccd']))

# ------------------------------------------------------------------ lights, room, table
lc = cfg['lighting']
dome = UsdLux.DomeLight.Define(stage, '/World/Lights/dome')
dome.CreateIntensityAttr(lc['dome_intensity']); dome.CreateColorAttr(Gf.Vec3f(*lc['dome_color']))
k = lc['key']
if k['type'] == 'rect':
    key = UsdLux.RectLight.Define(stage, '/World/Lights/key')          # emits along its -z: straight down
    key.CreateWidthAttr(k['width']); key.CreateHeightAttr(k['height'])
    set_pose(key.GetPrim(), pose(R.from_euler('xyz', k.get('rpy_deg', [0, 0, 0]), degrees=True).as_matrix(), k['pos']))
else:
    key = UsdLux.DistantLight.Define(stage, '/World/Lights/key')
    key.CreateAngleAttr(k.get('angle', 0.5))
    set_pose(key.GetPrim(), pose(R.from_euler('xyz', k['rpy_deg'], degrees=True).as_matrix()))
key.CreateIntensityAttr(k['intensity']); key.CreateColorAttr(Gf.Vec3f(*k['color']))

tc = cfg['table']
tmat = phys_mat('table', tc['friction'])
box('/World/table', [*tc['min_xy'], tc['top_z'] - tc['thickness']], [*tc['max_xy'], tc['top_z']], tc['look'], pmat=tmat)
def quad(path, lo, hi, z, spec, repeat=(1, 1)):
    """Horizontal quad with st (texture repeat) at height z."""
    m = mesh(path, np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]]),
             np.array([[0, 1, 2], [0, 2, 3]]), spec)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', F.TexCoord2fArray, UsdGeom.Tokens.vertex)
    rx, ry = repeat
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(rx, 0), Gf.Vec2f(rx, ry), Gf.Vec2f(0, ry)]))
    return m


G = 6.0   # floor: big quad, collider
fl = cfg['room']['floor_look']
gp = quad('/World/floor', [-G, -G], [G, G], cfg['ground_z'], fl, fl.get('repeat', (1, 1)))
UsdPhysics.CollisionAPI.Apply(gp.GetPrim())
if tc.get('top_texture'):     # textured skin 0.5 mm above the table collider (visual only)
    quad('/World/table_top_skin', tc['min_xy'], tc['max_xy'], tc['top_z'] + 0.0005, tc['top_texture'],
         tc['top_texture'].get('repeat', (1, 1)))
rm = cfg['room']
for name, lo, hi in [('wall_front', [rm['x_max'], -rm['y_half'], cfg['ground_z']], [rm['x_max'] + 0.05, rm['y_half'], rm['height']]),
                     ('wall_back', [rm['x_min'] - 0.05, -rm['y_half'], cfg['ground_z']], [rm['x_min'], rm['y_half'], rm['height']]),
                     ('wall_right', [rm['x_min'], -rm['y_half'] - 0.05, cfg['ground_z']], [rm['x_max'], -rm['y_half'], rm['height']]),
                     ('wall_left', [rm['x_min'], rm['y_half'], cfg['ground_z']], [rm['x_max'], rm['y_half'] + 0.05, rm['height']])]:
    box(f'/World/room/{name}', lo, hi, rm['wall_look'], collide=False)
for i, b in enumerate(rm.get('props', [])):     # background furniture seen by the side camera
    box(f'/World/room/prop_{i}', b['lo'], b['hi'], b['look'], collide=False)

# ------------------------------------------------------------------ robot (by reference, PhysX variant)
rc = cfg['robot']
robot = stage.DefinePrim(rc['prim'], 'Xform')
robot.GetReferences().AddReference(cfg['paths']['robot_usd'])
robot.GetVariantSets().GetVariantSet('Physics').SetVariantSelection(rc['variant'])
J = {p.GetName(): p for p in stage.Traverse()
     if p.GetTypeName() == 'PhysicsRevoluteJoint' and str(p.GetPath()).startswith(rc['prim'])}
report['joints'] = sorted(J)
for i, name in enumerate(rc['arm_joints']):
    d = UsdPhysics.DriveAPI.Apply(J[name], 'angular')
    d.CreateStiffnessAttr(rc['arm_stiffness']); d.CreateDampingAttr(rc['arm_damping'])
    d.CreateMaxForceAttr(rc['arm_max_force'][i]); d.CreateTargetPositionAttr(0.0)
g = UsdPhysics.DriveAPI.Apply(J[rc['gripper_joint']], 'angular')
g.CreateStiffnessAttr(rc['gripper_stiffness']); g.CreateDampingAttr(rc['gripper_damping'])
g.CreateMaxForceAttr(rc['gripper_max_force']); g.CreateTargetPositionAttr(0.0)
for name, mm in rc['mimic'].items():          # URDF mimic -> PhysX mimic constraint, no drive of its own
    p = J[name]
    d = UsdPhysics.DriveAPI.Apply(p, 'angular')
    d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(0.0)
    mj = PhysxSchema.PhysxMimicJointAPI.Apply(p, UsdPhysics.Tokens.rotZ)
    mj.CreateReferenceJointRel().SetTargets([J[rc['gripper_joint']].GetPath()])
    mj.CreateReferenceJointAxisAttr(UsdPhysics.Tokens.rotZ)
    mj.CreateGearingAttr(mm['gearing']); mj.CreateOffsetAttr(mm['offset'])
root = stage.GetPrimAtPath(rc['articulation_root'])
pa = PhysxSchema.PhysxArticulationAPI.Apply(root)
pa.CreateSolverPositionIterationCountAttr(pc['position_iterations'])
pa.CreateSolverVelocityIterationCountAttr(pc['velocity_iterations'])
pa.CreateEnabledSelfCollisionsAttr(False)
links = {p.GetName(): p for p in stage.Traverse()          # rigid bodies only (visual prims reuse the link names)
         if str(p.GetPath()).startswith(rc['articulation_root']) and p.HasAPI(UsdPhysics.RigidBodyAPI)}
ee = links['end_effector_link']
ma = UsdPhysics.MassAPI.Apply(ee)
ma.CreateMassAttr(rc['ee_link_mass']); ma.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-6, 1e-6, 1e-6))
fmat = phys_mat('fingers', rc['finger_friction'], combine=rc.get('finger_friction_combine'))
n_fcol = 0
for n in rc['finger_links']:
    bind(links[n], fmat, 'physics')
    # finger colliders live in instanced prototypes: de-instance so they can carry their own contact offsets
    for _ in range(4 if rc.get('finger_deinstance', True) else 0):   # nested instances: repeat until none left
        inst = [p for p in Usd.PrimRange(links[n]) if p.IsInstance()]
        if not inst: break
        for p in inst: p.SetInstanceable(False)
    for p in Usd.PrimRange(links[n]):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            fc = PhysxSchema.PhysxCollisionAPI.Apply(p)
            fc.CreateContactOffsetAttr(rc['finger_contact_offset']); fc.CreateRestOffsetAttr(rc['finger_rest_offset'])
            bind(p, fmat, 'physics'); n_fcol += 1
report['finger_colliders_with_offsets'] = n_fcol
for n in rc.get('armature_joints', {}):
    PhysxSchema.PhysxJointAPI.Apply(J[n]).CreateArmatureAttr(float(rc['armature_joints'][n]))
if rc.get('robot_gravity', True) is False:      # ideal gravity compensation (the Kinova controller has one)
    for p in Usd.PrimRange(robot):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
report['ee_link'] = str(ee.GetPath())

# ------------------------------------------------------------------ cameras
def camera(path, T_parent_opt, cam):
    c = UsdGeom.Camera.Define(stage, path)
    a = common.usd_camera_attrs(cam)
    c.CreateFocalLengthAttr(a['focalLength']); c.CreateHorizontalApertureAttr(a['horizontalAperture'])
    c.CreateVerticalApertureAttr(a['verticalAperture']); c.CreateClippingRangeAttr(Gf.Vec2f(*a['clippingRange']))
    c.CreateProjectionAttr('perspective')
    set_pose(c.GetPrim(), T_parent_opt @ common.OPT_TO_USD)
    return c

wc = cfg['cameras']['wrist']
camera(str(ee.GetPath()) + '/wrist_cam', common.optical_in_link(wc), wc)
camera('/World/side_cam', common.side_optical_in_base(cfg['cameras']['side']), cfg['cameras']['side'])

# ------------------------------------------------------------------ dock: box, lock, panel, tag
dc = cfg['dock']
P = np.array(dc['port_entry'], float)
Rd = Rz(dc.get('yaw_deg', 0.0))               # dock frame: u = into the dock (+x at yaw 0), v = left, w = up
D = pose(Rd, P)
lv, lf = read_obj(dc['lock_obj'])
foot = -lv[:, 1].min()                         # lock foot below the bore axis (lock_2: 40.12 mm)
Rl = Rd @ np.array(dc['lock_rot_cols'], float).T
lock_xf = UsdGeom.Xform.Define(stage, '/World/dock/lock')
set_pose(lock_xf.GetPrim(), pose(Rl, P))
lm = mesh('/World/dock/lock/mesh', lv, lf, dc['lock_look'])
UsdPhysics.CollisionAPI.Apply(lm.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(lm.GetPrim()).CreateApproximationAttr(dc['lock_collision'])
if dc['lock_collision'] == 'sdf':
    lsdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(lm.GetPrim())
    lsdf.CreateSdfResolutionAttr(int(dc['sdf_resolution']))
lmat = phys_mat('lock', dc['friction'])
bind(lm.GetPrim(), lmat, 'physics')
lcol = PhysxSchema.PhysxCollisionAPI.Apply(lm.GetPrim())
lcol.CreateContactOffsetAttr(dc['contact_offset']); lcol.CreateRestOffsetAttr(dc['rest_offset'])
bc = dc['box']
box_top = P[2] - foot
box('/World/dock/box', [bc['u'][0], bc['v'][0], tc['top_z']], [bc['u'][1], bc['v'][1], box_top], bc['look'],
    T=pose(Rd, [P[0], P[1], 0.0]))
pn = dc['panel']
box('/World/dock/panel', [pn['u'], pn['v'][0], box_top], [pn['u'] + pn['thickness'], pn['v'][1], pn['top_z']],
    pn['look'], T=pose(Rd, [P[0], P[1], 0.0]))
tg = cfg['tags']
off = np.array(tg['dock_tag_from_port'], float)          # [u (out of panel -> into dock), v (left), w (up)]
tag_c = P + Rd @ np.array([off[0] - 0.0006, off[1], off[2]])
tag_R = Rd @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # columns: tag x = -v, y = +w, z = -u
tag_quad('/World/dock/tag', pose(tag_R, tag_c), tg['dock_tag']['black'], tg['dock_tag']['texture'], tg['black_frac'])
report['dock'] = {'port_entry': P.tolist(), 'yaw_deg': dc.get('yaw_deg', 0.0), 'lock_foot_mm': foot * 1000,
                  'box_top_z': box_top, 'dock_tag_centre': tag_c.round(4).tolist()}

# ------------------------------------------------------------------ cap (dynamic)
cc = cfg['cap']
cv, cf = read_obj(cc['obj'])
yaw = cc['tag_yaw_deg'] + cc['mesh_yaw_from_tag_deg']
T_cap = pose(Rz(yaw), [cc['xy'][0], cc['xy'][1], tc['top_z']])
cap = UsdGeom.Xform.Define(stage, '/World/cap')
set_pose(cap.GetPrim(), T_cap)
head = np.all(cv[cf][:, :, 2] >= cc['head_z_min'] - 1e-6, axis=1)
mesh('/World/cap/visual_body', cv, cf[~head], cc['body_look'])
mesh('/World/cap/visual_head', cv, cf[head], cc['head_look'])
col = mesh('/World/cap/collision', cv, cf, purpose='guide')
UsdPhysics.CollisionAPI.Apply(col.GetPrim())
mc = UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim())
if cc['collision'] == 'sdf':
    mc.CreateApproximationAttr('sdf')
    sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(col.GetPrim())
    sdf.CreateSdfResolutionAttr(int(cc['sdf_resolution']))
    sdf.CreateSdfSubgridResolutionAttr(int(cc.get('sdf_subgrid_resolution', 6)))
    sdf.CreateSdfNarrowBandThicknessAttr(float(cc.get('sdf_narrow_band', 0.01)))
else:
    mc.CreateApproximationAttr('convexDecomposition')
    cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(col.GetPrim())
    cd.CreateMaxConvexHullsAttr(64); cd.CreateVoxelResolutionAttr(1000000); cd.CreateShrinkWrapAttr(True)
pcol = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
pcol.CreateContactOffsetAttr(cc['contact_offset']); pcol.CreateRestOffsetAttr(cc['rest_offset'])
bind(col.GetPrim(), phys_mat('cap', cc['friction']), 'physics')
UsdPhysics.RigidBodyAPI.Apply(cap.GetPrim())
UsdPhysics.MassAPI.Apply(cap.GetPrim()).CreateMassAttr(cc['mass'])
prb = PhysxSchema.PhysxRigidBodyAPI.Apply(cap.GetPrim())
prb.CreateSolverPositionIterationCountAttr(pc['position_iterations'])
prb.CreateSolverVelocityIterationCountAttr(pc['velocity_iterations'])
ct = tg['cap_tag']   # tag x = mesh +y, tag y = mesh -x ([TEAM] lug_angle_in_pipe_deg 90), on the head top
tag_quad('/World/cap/tag', pose(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float), [0, 0, cv[:, 2].max() + 0.0004]),
         ct['black'], ct['texture'], tg['black_frac'])
report['cap'] = {'obj': cc['obj'], 'pose_xyz': T_cap[:3, 3].round(4).tolist(), 'mesh_yaw_deg': yaw,
                 'collision': cc['collision'], 'head_faces': int(head.sum()), 'body_faces': int((~head).sum())}

# ------------------------------------------------------------------ distractors (versions only)
for i, d in enumerate(cfg.get('distractors', [])):
    path = f'/World/distractors/d{i}_{d["name"]}'
    if d['kind'] == 'box':
        box(path, np.array(d['lo']), np.array(d['hi']), d['look'], pmat=tmat)
    elif d['kind'] == 'mesh':                  # static part lying on the table
        v, f = read_obj(d['obj'])
        xf = UsdGeom.Xform.Define(stage, path)
        set_pose(xf.GetPrim(), pose(R.from_euler('xyz', d['rpy_deg'], degrees=True).as_matrix(), d['pos']))
        m = mesh(f'{path}/mesh', v, f, d['look'])
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
    elif d['kind'] == 'buzzer':                # base plate with a flat tag + dome button 10 cm along the tag's -y
        c = np.array(d['tag_xy'] + [tc['top_z']])
        Rb = Rz(d['tag_yaw_deg'])
        box(f'{path}/plate', [-0.06, -0.16, 0], [0.06, 0.04, 0.004], d['plate_look'], T=pose(Rb, c))
        tag_quad(f'{path}/tag', pose(Rb, c + [0, 0, 0.0045]), d['tag_black'], d['tag_texture'], tg['black_frac'])
        btn = UsdGeom.Cylinder.Define(stage, f'{path}/button')
        btn.CreateRadiusAttr(0.035); btn.CreateHeightAttr(0.05); btn.CreateAxisAttr('Z')
        set_pose(btn.GetPrim(), pose(Rb, c + Rb @ [0, -d['button_dist'], 0.029]))
        bind(btn.GetPrim(), look(f'{path.strip("/").replace("/", "_")}_btn', d['button_look']))
        UsdPhysics.CollisionAPI.Apply(btn.GetPrim())

out_dir = os.path.join(common.OUT, args.version)
os.makedirs(out_dir, exist_ok=True)
usd_path = os.path.join(out_dir, 'refuel_scene.usd')
stage.GetRootLayer().Export(usd_path)
report['saved'] = usd_path
json.dump(report, open(os.path.join(out_dir, 'build_report.json'), 'w'), indent=1)
print('[build]', json.dumps(report), flush=True)
app.close()
