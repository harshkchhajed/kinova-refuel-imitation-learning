"""Phase 3: put one randomization draw (randomize.py) on the LIVE stage, at runtime (the USD file is unchanged).
Import only after SimulationApp started. Every target keeps its as-built value, so look=None restores v0_real.

- set_dock(dock): whole dock (lock, box, panel, tag, skins) moved by a transform on /World/dock about the nominal port
  entry; the box stays on the table (its height absorbs dz). Call BEFORE world.reset() (static colliders are re-parsed
  on play); the collider probe (seg_checks.probe3) then checks the moved geometry.
- apply(look): lights, surface materials, cap colours, tags, buzzer, wrist camera intrinsics / hand-eye, clutter.
  Visual only: skins and clutter carry no collider, so C1 (collider state vs the built USD) is unchanged."""
import os

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
from scipy.spatial.transform import Rotation as R

import common

F = Sdf.ValueTypeNames
SURF_PRIMS = {'table': ['/World/table_top_skin', '/World/table/geom'],
              'box': ['/World/dock/box/geom', '/World/dock3/box_front', '/World/dock3/box_top'],
              'panel': ['/World/dock/panel/geom', '/World/dock3/panel_front'],
              'walls': [f'/World/room/wall_{w}/geom' for w in ('front', 'back', 'right', 'left')],
              'floor': ['/World/floor'], 'props': ['/World/room/prop_0/geom']}
SKINS = ['/World/dock3/box_front', '/World/dock3/box_top', '/World/dock3/panel_front']
BUZZER = ['/World/distractors/d0_buzzer/plate', '/World/distractors/d0_buzzer/tag', '/World/distractors/d0_buzzer/button']
TARGET = np.array([0.55, -0.16, 0.25])        # lights aim at the dock area


def M(T):
    return Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())


def npT(m):
    return np.array(m, float).T


def pose(Rm=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = t; return T


def Rz(deg):
    return R.from_euler('z', deg, degrees=True).as_matrix()


def set_T(prim, T):
    x = UsdGeom.Xformable(prim); x.ClearXformOpOrder(); x.AddTransformOp().Set(M(T))


def look_at(eye, tgt):
    """Pose whose -z looks from eye at tgt (USD lights and cameras emit / look along -z)."""
    z = eye - tgt; z /= np.linalg.norm(z); x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0]); y = np.cross(z, x)
    return pose(np.c_[x, y, z], eye)


def sph(az, el, d):
    a, e = np.radians(az), np.radians(el)
    return TARGET + d * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


class LookApplier:
    def __init__(self, stage, cfg, here, ee_path):
        self.st, self.cfg, self.here = stage, cfg, here
        dc = cfg['dock']; self.P0 = np.array(dc['port_entry'], float); self.yaw0 = float(dc.get('yaw_deg', 0.0))
        self.Rd0 = Rz(self.yaw0); self.zt = cfg['table']['top_z']
        self.foot = 0.04012; self.box_top = self.P0[2] - self.foot           # lock_2 foot (build_report lock_foot_mm)
        self.cam = stage.GetPrimAtPath(ee_path + '/wrist_cam'); c = UsdGeom.Camera(self.cam)
        self.cam0 = {'T': npT(UsdGeom.Xformable(self.cam).GetLocalTransformation()),
                     'h': c.GetHorizontalApertureAttr().Get(), 'v': c.GetVerticalApertureAttr().Get()}
        self.bind0 = {p: UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(p)).GetDirectBinding().GetMaterialPath()
                      for ps in SURF_PRIMS.values() for p in ps if stage.GetPrimAtPath(p).IsValid()}
        self.light0 = {}
        for n in ('dome', 'key'):
            lp = stage.GetPrimAtPath(f'/World/Lights/{n}'); la = UsdLux.LightAPI(lp)
            self.light0[n] = (la.GetIntensityAttr().Get(), la.GetColorAttr().Get(), npT(UsdGeom.Xformable(lp).GetLocalTransformation()))
        self.tag0 = {k: npT(UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetLocalTransformation())
                     for k, p in (('dock', '/World/dock/tag'), ('cap', '/World/cap/tag'))}
        self.tagtex0 = {k: stage.GetPrimAtPath(f'/World/Looks/{m}/tex').GetAttribute('inputs:file').Get()
                        for k, m in (('dock', 'World_dock_tag'), ('cap', 'World_cap_tag'))}
        self.capcol0 = {k: stage.GetPrimAtPath(f'/World/Looks/World_cap_visual_{k}/Shader').GetAttribute('inputs:diffuseColor').Get()
                        for k in ('head', 'body')}
        UsdGeom.Xform.Define(stage, '/World/dock')            # typeless at build: make it Xformable (identity)
        set_T(stage.GetPrimAtPath('/World/dock'), np.eye(4)); self.Td = np.eye(4)
        self._skins(); self._materials(); self._extras()

    # ------------------------------------------------------------------ build-once helpers
    def _quad(self, path, corners):
        m = UsdGeom.Mesh.Define(self.st, path)
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, c)) for c in corners]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([4])); m.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        m.CreateSubdivisionSchemeAttr('none'); m.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', F.TexCoord2fArray, UsdGeom.Tokens.vertex)
        return m

    def _skins(self):
        """Textured visual skins on the faces the wrist camera sees (Cubes carry no st): box front, box top, panel front.
        Under /World/dock3 inside the dock transform (re-parented: /World/dock3 follows /World/dock by its own op)."""
        dc = self.cfg['dock']; b, pn = dc['box'], dc['panel']
        D = lambda u, v, w: self.P0 + self.Rd0 @ np.array([u, v, w])          # noqa: E731
        wt = self.box_top - self.P0[2]; wz = self.zt - self.P0[2]
        UsdGeom.Xform.Define(self.st, '/World/dock3')
        self.skin_geo = {
            '/World/dock3/box_front': [D(-0.0005, b['v'][0], wz), D(-0.0005, b['v'][1], wz), D(-0.0005, b['v'][1], wt), D(-0.0005, b['v'][0], wt)],
            '/World/dock3/box_top': [D(b['u'][0], b['v'][0], wt + 0.0005), D(b['u'][1], b['v'][0], wt + 0.0005),
                                     D(b['u'][1], b['v'][1], wt + 0.0005), D(b['u'][0], b['v'][1], wt + 0.0005)],
            '/World/dock3/panel_front': [D(pn['u'] - 0.0003, pn['v'][0], wt), D(pn['u'] - 0.0003, pn['v'][1], wt),
                                         D(pn['u'] - 0.0003, pn['v'][1], pn['top_z'] - self.P0[2]), D(pn['u'] - 0.0003, pn['v'][0], pn['top_z'] - self.P0[2])]}
        for p, c in self.skin_geo.items():
            self._quad(p, c)

    def _materials(self):
        self.mat = {}
        for s in SURF_PRIMS:
            path = f'/World/Looks3/{s}'; m = UsdShade.Material.Define(self.st, path)
            sh = UsdShade.Shader.Define(self.st, f'{path}/Shader'); sh.CreateIdAttr('UsdPreviewSurface')
            rd = UsdShade.Shader.Define(self.st, f'{path}/st'); rd.CreateIdAttr('UsdPrimvarReader_float2')
            rd.CreateInput('varname', F.Token).Set('st')
            tx = UsdShade.Shader.Define(self.st, f'{path}/tex'); tx.CreateIdAttr('UsdUVTexture')
            tx.CreateInput('st', F.Float2).ConnectToSource(rd.ConnectableAPI(), 'result')
            for w in ('wrapS', 'wrapT'):
                tx.CreateInput(w, F.Token).Set('repeat')
            tx.CreateInput('sourceColorSpace', F.Token).Set('sRGB')
            tx.CreateInput('file', F.Asset).Set(self._tex(None))
            tx.CreateInput('scale', F.Float4).Set(Gf.Vec4f(1, 1, 1, 1))
            sh.CreateInput('diffuseColor', F.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
            sh.CreateInput('roughness', F.Float).Set(0.6); sh.CreateInput('metallic', F.Float).Set(0.0)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
            self.mat[s] = (m, sh, tx)

    def _extras(self):
        for i in range(2):
            lt = UsdLux.SphereLight.Define(self.st, f'/World/Lights3/x{i}'); lt.CreateTreatAsPointAttr(False)
            UsdLux.LightAPI(lt.GetPrim()).CreateNormalizeAttr().Set(True); UsdGeom.Imageable(lt).MakeInvisible()
        self.clut = []
        for i in range(3):
            c = UsdGeom.Cube.Define(self.st, f'/World/clutter3/c{i}'); c.CreateSizeAttr(1.0)
            m = UsdShade.Material.Define(self.st, f'/World/Looks3/clutter{i}')
            sh = UsdShade.Shader.Define(self.st, f'/World/Looks3/clutter{i}/Shader'); sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor', F.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5)); sh.CreateInput('roughness', F.Float).Set(0.6)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(m); c.MakeInvisible(); self.clut.append((c, sh))

    def _tex(self, i):
        return os.path.join(self.here, 'assets', 'tex3', 'white.png' if i is None else f'tex3_{i:02d}.png')

    # ------------------------------------------------------------------ dock (physics: before world.reset())
    def dock_T(self, dock):
        P = self.P0 + np.array([dock['dx_mm'], dock['dy_mm'], dock['dz_mm']]) * 1e-3
        return pose(Rz(dock['dyaw_deg']), P) @ pose(t=-self.P0), P, self.yaw0 + dock['dyaw_deg']

    def set_dock(self, dock):
        """Returns (port entry P, yaw deg) of the moved dock; the caller updates cfg / the port frame."""
        T, P, yaw = self.dock_T(dock); dz = dock['dz_mm'] * 1e-3
        for p in ('/World/dock', '/World/dock3'):
            set_T(self.st.GetPrimAtPath(p), T)
        b = self.cfg['dock']['box']; lo = np.array([b['u'][0], b['v'][0], self.zt - dz]); hi = np.array([b['u'][1], b['v'][1], self.box_top])
        set_T(self.st.GetPrimAtPath('/World/dock/box'), pose(self.Rd0, [self.P0[0], self.P0[1], 0.0]) @ pose(t=(lo + hi) / 2))
        g = UsdGeom.Xformable(self.st.GetPrimAtPath('/World/dock/box/geom'))
        [op for op in g.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale][0].Set(Gf.Vec3f(*(hi - lo).tolist()))
        c = [np.array(x) for x in self.skin_geo['/World/dock3/box_front']]
        c[0][2] = c[1][2] = self.zt - dz
        UsdGeom.Mesh(self.st.GetPrimAtPath('/World/dock3/box_front')).GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, x)) for x in c]))
        self.Td = T
        return P, yaw

    # ------------------------------------------------------------------ look (images only)
    def apply(self, look):
        nominal = look is None or look.get('nominal')
        self._lights(None if nominal else look['light'])
        self._surfaces(None if nominal else look['materials'])
        self._cap(None if nominal else look['cap'])
        tags = (look or {}).get('tags') or {}
        for k in ('dock', 'cap'):
            self._tag(k, tags.get(k, {'mode': 'real', 'scale': 1.0, 'shift_mm': [0, 0], 'id': None}))
        for p in BUZZER:
            im = UsdGeom.Imageable(self.st.GetPrimAtPath(p))
            im.MakeVisible() if tags.get('buzzer_on', True) else im.MakeInvisible()
        self._camera(None if nominal else look['camera'])
        self._clutter([] if nominal else look['clutter'])

    def _light(self, prim, inten, kelvin, color):
        la = UsdLux.LightAPI(prim); la.CreateIntensityAttr().Set(float(inten))
        la.CreateEnableColorTemperatureAttr().Set(kelvin is not None)
        if kelvin is not None:
            la.CreateColorTemperatureAttr().Set(float(kelvin)); la.CreateColorAttr().Set(Gf.Vec3f(1, 1, 1))
        else:
            la.CreateColorAttr().Set(color)

    def _lights(self, L):
        dome, key = self.st.GetPrimAtPath('/World/Lights/dome'), self.st.GetPrimAtPath('/World/Lights/key')
        xs = [self.st.GetPrimAtPath(f'/World/Lights3/x{i}') for i in range(2)]
        if L is None:
            for n, p in (('dome', dome), ('key', key)):
                i0, c0, T0 = self.light0[n]; self._light(p, i0, None, c0)
                if n == 'key':
                    set_T(p, T0)
            for x in xs:
                UsdGeom.Imageable(x).MakeInvisible()
            return
        ev = 2.0 ** L['exposure_ev']
        self._light(dome, self.light0['dome'][0] * L['dome']['scale'] * ev, L['dome']['kelvin'], None)
        k = L['key']; self._light(key, self.light0['key'][0] * k['scale'] * ev, k['kelvin'], None)
        set_T(key, look_at(sph(k['az_deg'], k['el_deg'], k['dist_m']), TARGET))
        key_power = self.light0['key'][0] * 1.2 * 0.3                       # rect intensity x area (cfg 1.2 x 0.3 m)
        for i, x in enumerate(xs):
            if i < len(L['extra']):
                e = L['extra'][i]; self._light(x, 0.5 * key_power * e['scale'] * ev, e['kelvin'], None)
                UsdLux.SphereLight(x).CreateRadiusAttr().Set(float(e['radius_m']))
                set_T(x, pose(t=sph(e['az_deg'], e['el_deg'], e['dist_m']))); UsdGeom.Imageable(x).MakeVisible()
            else:
                UsdGeom.Imageable(x).MakeInvisible()

    def _surfaces(self, mats):
        for p in SKINS:
            im = UsdGeom.Imageable(self.st.GetPrimAtPath(p))
            im.MakeInvisible() if mats is None else im.MakeVisible()
        for s, prims in SURF_PRIMS.items():
            if mats is None:
                for p in prims:
                    if p in self.bind0:
                        UsdShade.MaterialBindingAPI(self.st.GetPrimAtPath(p)).Bind(UsdShade.Material.Get(self.st, self.bind0[p]))
                continue
            d = mats[s]; m, sh, tx = self.mat[s]
            tx.GetInput('file').Set(self._tex(d['tex'])); tx.GetInput('scale').Set(Gf.Vec4f(*d['tint'], 1.0))
            sh.GetInput('roughness').Set(float(d['rough']))
            for p in prims:
                prim = self.st.GetPrimAtPath(p)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(m)
                if prim.IsA(UsdGeom.Mesh):                                    # tiles per metre on the quads
                    pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                    e1, e2 = np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[3] - pts[0])
                    rx, ry = e1 * d['repeat'], e2 * d['repeat']
                    UsdGeom.PrimvarsAPI(prim).GetPrimvar('st').Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(rx, 0), Gf.Vec2f(rx, ry), Gf.Vec2f(0, ry)]))

    def _cap(self, c):
        for k in ('head', 'body'):
            a = self.st.GetPrimAtPath(f'/World/Looks/World_cap_visual_{k}/Shader').GetAttribute('inputs:diffuseColor')
            a.Set(self.capcol0[k] if c is None else Gf.Vec3f(*c[f'{k}_rgb']))

    def _tag(self, k, t):
        prim = self.st.GetPrimAtPath('/World/dock/tag' if k == 'dock' else '/World/cap/tag'); im = UsdGeom.Imageable(prim)
        if t['mode'] == 'none':
            im.MakeInvisible(); return
        im.MakeVisible()
        f = self.st.GetPrimAtPath(f'/World/Looks/World_{k}_tag/tex').GetAttribute('inputs:file')
        f.Set(self.tagtex0[k] if t['mode'] == 'real' else os.path.join(self.here, 'assets', f'aruco_4x4_50_id{t["id"]}.png'))
        dv, dw = np.array(t.get('shift_mm', [0, 0])) * 1e-3; s = t.get('scale', 1.0)     # tag x = -v, y = +w
        set_T(prim, self.tag0[k] @ pose(t=[-dv, dw, 0]) @ np.diag([s, s, 1.0, 1.0]))

    def _camera(self, c):
        cam = UsdGeom.Camera(self.cam); wc = self.cfg['cameras']['wrist']
        if c is None:
            set_T(self.cam, self.cam0['T']); cam.GetHorizontalApertureAttr().Set(self.cam0['h'])
            cam.GetVerticalApertureAttr().Set(self.cam0['v']); cam.CreateVerticalApertureOffsetAttr().Set(0.0); return
        D = pose(R.from_rotvec(np.radians(c['he_rot_deg'])).as_matrix(), np.array(c['he_t_mm']) * 1e-3)   # optical frame
        set_T(self.cam, common.optical_in_link(wc) @ D @ common.OPT_TO_USD)
        fx, fy = wc['fx'] * c['fx_scale'], wc['fy'] * c['fx_scale']
        cam.GetHorizontalApertureAttr().Set(wc['width'] / fx); cam.GetVerticalApertureAttr().Set(wc['height'] / fy)
        cam.CreateVerticalApertureOffsetAttr().Set(float(c['cy_px'] / fy))     # focal length 1: 1 px = 1/f aperture

    def _clutter(self, items):
        for i, (c, sh) in enumerate(self.clut):
            if i >= len(items):
                c.MakeInvisible(); continue
            it = items[i]; sz = np.array(it['size'])
            if it['zone'] == 'table':
                T = pose(Rz(it['yaw_deg']), [it['x'], it['y'], self.zt + sz[2] / 2])
            else:                                          # dock frame, on the box top, moves with the dock
                p = self.P0 + self.Rd0 @ np.array([it['u'], it['v'], 0.0]); p[2] = self.box_top + sz[2] / 2
                T = self.Td @ pose(self.Rd0 @ Rz(it['yaw_deg']), p)
            set_T(c.GetPrim(), T @ np.diag([*sz, 1.0])); sh.GetInput('diffuseColor').Set(Gf.Vec3f(*it['rgb'])); c.MakeVisible()
