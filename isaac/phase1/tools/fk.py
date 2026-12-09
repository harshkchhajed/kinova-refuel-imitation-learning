"""Numpy FK for the Gen3 Lite 2F from its URDF (laptop analysis: camera fits, frame checks)."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R

def _T(xyz, rpy):
    T = np.eye(4); T[:3, :3] = R.from_euler('xyz', rpy).as_matrix(); T[:3, 3] = xyz; return T

class FK:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        self.j = {}
        for j in root.findall('joint'):
            o = j.find('origin'); a = j.find('axis')
            self.j[j.find('child').get('link')] = dict(
                name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
                T=_T([float(x) for x in o.get('xyz').split()], [float(x) for x in o.get('rpy').split()]) if o is not None else np.eye(4),
                axis=np.array([float(x) for x in a.get('xyz').split()]) if a is not None else np.zeros(3))

    def link(self, name, q):
        """q: dict joint name -> rad. Returns 4x4 base_link -> link."""
        chain = []
        while name in self.j and name != 'base_link':
            chain.append(self.j[name]); name = self.j[name]['parent']
        T = np.eye(4)
        for jt in reversed(chain):
            T = T @ jt['T']
            if jt['type'] in ('revolute', 'continuous') and jt['name'] in q:
                Tj = np.eye(4); Tj[:3, :3] = R.from_rotvec(jt['axis'] * q[jt['name']]).as_matrix(); T = T @ Tj
        return T

ARM = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
# hand-eye end_effector_link -> camera_link (team calibration 12-05)
HE_T = np.array([-0.06080, 0.00903, 0.04891]); HE_Q = np.array([-0.000668, -0.706008, 0.000661, 0.708203])
# camera_link (x fwd, y left, z up) -> colour optical (z fwd, x right, y down): RealSense convention, zero offset ASSUMED
OPT = np.eye(4); OPT[:3, :3] = R.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2]).as_matrix()

def cam_optical(fk, q6):
    q = dict(zip(ARM, q6))
    T_ee = fk.link('end_effector_link', q)
    H = np.eye(4); H[:3, :3] = R.from_quat(HE_Q).as_matrix(); H[:3, 3] = HE_T
    return T_ee @ H @ OPT
