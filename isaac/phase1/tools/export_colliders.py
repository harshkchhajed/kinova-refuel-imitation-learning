"""Server (plain python in env6, no Kit): export the lock and cap collision meshes of a built scene in WORLD
coordinates (world transform composed by USD itself) -> out/<version>/colliders.npz. For the bore pictures."""
import sys, numpy as np
from pxr import Usd, UsdGeom
v = sys.argv[1] if len(sys.argv) > 1 else 'v0_real'
st = Usd.Stage.Open(f'out/{v}/refuel_scene.usd')
out = {}
for name, path in [('lock', '/World/dock/lock/mesh'), ('cap', '/World/cap/collision')]:
    m = UsdGeom.Mesh(st.GetPrimAtPath(path))
    pts = np.array(m.GetPointsAttr().Get(), float)
    M = np.array(UsdGeom.Xformable(m.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    out[name + '_v'] = pts @ M[:3, :3] + M[3, :3]          # Gf row-vector convention
    out[name + '_f'] = np.array(m.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
    out[name + '_M'] = M
np.savez(f'out/{v}/colliders.npz', **out)
print({k: getattr(x, 'shape', None) for k, x in out.items()})
