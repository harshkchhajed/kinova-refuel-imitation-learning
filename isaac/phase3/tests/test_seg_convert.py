"""Unit tests of the segment converter (seg_convert.py, tools/to_lerobot_segment.py). unittest (no pytest in
the ACT venv). Synthetic episodes for the rules; real data when present locally.

    nice -n 19 $ACT_VENV/bin/python -m unittest discover -s tests -v"""
import glob
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import seg_convert as sc  # noqa: E402

PHASES = ['none', 'pick', 'carry', 'insert', 'lock', 'release']
REAL = os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set')
REC10B = sorted(glob.glob(os.path.join(HERE, '..', 'phase2', 'out', 'v0_real', 'episodes', 'isaac_v0_real_s00*')))
P3 = sorted(glob.glob(os.path.join(HERE, 'out/v0_real/bench/live_1_p0/seg_train_s*')))


def make_ep(d, phase, qpos, steps, cmd_grip=None, sim=None, images=True):
    os.makedirs(d, exist_ok=True)
    z = {'t': np.arange(len(phase)) * 0.1, 't_sim': np.arange(len(phase)) * 0.1, 'qpos': qpos,
         'phase': np.asarray(phase, np.int16), 'phases': np.array(PHASES)}
    if cmd_grip is not None:
        z['cmd_grip'] = cmd_grip
    np.savez(os.path.join(d, 'data.npz'), **z)
    labels = {'success': True, 'real': sim is None, 'steps': steps}
    if sim is not None:
        labels['sim'] = sim
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump({'name': os.path.basename(d), 'frames': len(phase), 'labels': labels}, f)
    if images:
        os.makedirs(os.path.join(d, 'wrist'))
        for k in range(len(phase)):
            cv2.imwrite(os.path.join(d, 'wrist', f'{k:06d}.jpg'), np.full((240, 320, 3), 100, np.uint8))


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def full_task(self, still=()):
        """40 frames: pick 0-9, carry 10-14, insert 15-29 (align 15-19), lock 30-32, release 33-39 (lock_home 37-39)."""
        phase = [1] * 10 + [2] * 5 + [3] * 15 + [4] * 3 + [5] * 7
        q = np.zeros((40, 7)); q[:, 0] = np.arange(40) * 1e-3; q[:, 6] = 0.6; q[36:, 6] = 0.0
        for k in still:
            q[k + 1:, 0] -= 1e-3                      # frame k -> k+1 does not move
        steps = [['pick', True, 1.0, ''], ['carry', True, 0.5, ''], ['align', True, 0.5, ''], ['insert', True, 1.0, ''],
                 ['lock', True, 0.3, ''], ['release', True, 0.4, ''], ['lock_home', True, 0.3, '']]
        return phase, q, steps

    def test_segment_boundaries_full_task(self):
        phase, q, steps = self.full_task()
        make_ep(os.path.join(self.tmp, 'r'), phase, q, steps)
        z, m = sc.load(os.path.join(self.tmp, 'r'))
        self.assertEqual(sc.segment_window(z, m), (20, 37))        # standoff after align, end before lock_home

    def test_segment_boundaries_phase3(self):
        phase = [3] * 20 + [4] * 5 + [5] * 10
        q = np.zeros((35, 7)); q[:, 0] = np.arange(35) * 1e-3
        make_ep(os.path.join(self.tmp, 's'), phase, q, [['insert', True, 1.9, '']], np.ones(35), sim={'segment': True})
        z, m = sc.load(os.path.join(self.tmp, 's'))
        self.assertEqual(sc.segment_window(z, m), (0, 35))

    def test_action_alignment_and_trim(self):
        phase, q, steps = self.full_task(still=(24, 25))
        g = np.r_[np.ones(36), np.zeros(4)]
        ep = os.path.join(self.tmp, 'a'); make_ep(ep, phase, q, steps, g, sim={'segment': False})
        v = sc.episode_view(ep, ahead=1)
        idx = v['idx']
        self.assertNotIn(24, idx); self.assertNotIn(25, idx)        # the two still frames are dropped
        self.assertNotIn(36, idx)                                   # the last window frame is dropped
        z, _ = sc.load(ep)
        for j in range(len(idx) - 1):                              # action[k] = qpos of the NEXT kept frame
            np.testing.assert_allclose(v['action'][j, :6], z['qpos'][idx[j + 1], :6])
            self.assertEqual(v['action'][j, 6], g[idx[j + 1]])
        np.testing.assert_allclose(v['action'][-1, :6], z['qpos'][36, :6])    # last kept -> window end
        self.assertEqual(v['stats']['removed'], 3)
        self.assertAlmostEqual(v['stats']['removed_pct'], 100 * 3 / 17, places=2)

    def test_ahead_3_is_default(self):
        phase, q, steps = self.full_task()
        ep = os.path.join(self.tmp, 'b'); make_ep(ep, phase, q, steps, np.ones(40), sim={'segment': False})
        v = sc.episode_view(ep); z, _ = sc.load(ep)
        self.assertEqual(v['stats']['ahead'], 3)
        np.testing.assert_allclose(v['action'][0, :6], z['qpos'][v['idx'][3], :6])

    def test_gripper_mapping(self):
        phase, q, steps = self.full_task()
        q[:, 6] = np.r_[np.full(30, 0.70), np.full(10, -0.05)]       # real raw: held 0.70, open -0.05
        ep = os.path.join(self.tmp, 'g'); make_ep(ep, phase, q, steps)   # no cmd_grip: finger stands in
        v = sc.episode_view(ep)
        self.assertTrue(set(np.unique(v['state'][:, 6])) <= {0.0, 1.0})
        self.assertTrue(set(np.unique(v['action'][:, 6])) <= {0.0, 1.0})
        self.assertEqual(v['stats']['gripper_action'].split()[0], 'finger')
        self.assertEqual(sc.GRIP_HELD, 0.36)
        for raw, want in ((0.64, 1.0), (0.70, 1.0), (0.0, 0.0), (-0.05, 0.0), (0.36, 1.0), (0.35, 0.0)):
            self.assertEqual(float(raw >= sc.GRIP_HELD), want)

    def test_image_keeps_still_frame(self):
        phase, q, steps = self.full_task(still=(24,))
        ep = os.path.join(self.tmp, 'i'); make_ep(ep, phase, q, steps, np.ones(40), sim={'segment': False})
        cv2.imwrite(os.path.join(ep, 'wrist', '000025.jpg'), np.full((240, 320, 3), 160, np.uint8))   # scene moved
        v = sc.episode_view(ep)
        self.assertIn(24, v['idx']); self.assertEqual(v['stats']['kept_by_image_only'], 1)

    def test_insert_step_is_kept(self):
        """The slowest sim push (2 mm/s, about 0.7e-3 rad/frame) stays above the joint threshold."""
        self.assertLess(sc.JOINT_THR * 2, 0.7e-3)
        q = np.zeros((20, 7)); q[:, 2] = np.arange(20) * 0.7e-3
        self.assertEqual(int(sc.keep_mask(q)[0].sum()), 19)


@unittest.skipUnless(os.path.isdir(REAL) and REC10B and P3, 'real or recorded episodes not present')
class RealData(unittest.TestCase):
    def test_windows(self):
        z, m = sc.load(REAL); self.assertEqual(sc.segment_window(z, m), (1061, 1618))
        z, m = sc.load(REC10B[0]); self.assertEqual(sc.segment_window(z, m), (1061, 1619))
        z, m = sc.load(P3[0]); s, e = sc.segment_window(z, m); self.assertEqual((s, e), (0, len(z['qpos'])))

    def test_same_features_sim_real(self):
        """The converter writes identical LeRobot features for a real and a sim episode."""
        try:
            sys.path.insert(0, os.path.join(HERE, 'tools')); import to_lerobot_segment as tl  # noqa: E401
        except ImportError as e:
            self.skipTest(str(e))
        tmp = tempfile.mkdtemp()
        try:
            out = {}
            for k, ep in (('real', REAL), ('sim', P3[0])):
                tl.main(['--episodes', ep, '--root', os.path.join(tmp, k)])
                out[k] = json.load(open(os.path.join(tmp, k, 'meta', 'info.json')))['features']
            self.assertEqual(out['real'], out['sim'])
        finally:
            shutil.rmtree(tmp)


if __name__ == '__main__':
    unittest.main()
