"""Episode writer in the real ep_record layout (refuel_learning/episode_recorder.py, as recorded in real_team_001).

OUT/NAME/data.npz   t [T] f8 (s since the episode start; SIM time here), t_sim [T] f8 (sim clock at the frame; the
                    real file has the joint_states stamp), qpos [T,7] f8 (joint_1..6 + right_finger_bottom_joint),
                    phase [T] i2, phases <U7 (none pick carry insert lock release, real_team_001 indices)
                    + cmd_q [T,6] f8, cmd_grip [T] f8: the newer ep_record's command fields (review C5): commanded
                    joint target at the frame and the binary gripper command (0 open / 1 close).
OUT/NAME/wrist/000000.jpg, ext/000000.jpg: BGR, cv2.resize INTER_LINEAR to 320x240, JPEG quality 90.
OUT/NAME/meta.json  the real_team_001 fields: name, t0_wall, frames, seconds, rate_hz, image_size, topics, labels, joints.
Per-frame sim truth (cap pose, push force, in-hand pose) goes to OUT/_sim_truth/NAME.npz, outside the episode folder;
a preview video (wrist | ext side by side from the saved JPEGs, 10 fps = real time) to OUT/_videos/NAME.mp4.
No Isaac imports: the format check and the tests use it too."""
import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

JOINTS = [f'joint_{i}' for i in range(1, 7)] + ['right_finger_bottom_joint']
REAL_KEYS = {'t': 'float64', 't_sim': 'float64', 'qpos': 'float64', 'phase': 'int16', 'phases': '<U7'}
META_KEYS = ['name', 't0_wall', 'frames', 'seconds', 'rate_hz', 'image_size', 'topics', 'labels', 'joints']


def save_jpg(path, rgb, size=(320, 240), quality=90):
    """Exactly the real recorder: BGR, cv2.resize (INTER_LINEAR) to 320x240, JPEG quality 90."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, quality])


class EpisodeRecorder:
    def __init__(self, out, name, phases, rate_hz=10.0, size=(320, 240), topics=None, images=True):
        self.final = os.path.join(out, name)
        if os.path.exists(os.path.join(self.final, 'meta.json')):
            raise FileExistsError(f'{self.final} is a finished episode')
        self.dir = self.final + '.partial'       # renamed to NAME on close: an unfinished folder never looks valid
        shutil.rmtree(self.dir, ignore_errors=True)
        self.images = images
        if images:
            os.makedirs(os.path.join(self.dir, 'wrist')); os.makedirs(os.path.join(self.dir, 'ext'))
        else:
            os.makedirs(self.dir)
        self.out, self.name, self.phases, self.rate, self.size = out, name, list(phases), float(rate_hz), tuple(size)
        self.topics = topics or {}
        self.t0_wall = time.time()
        self.cols = {k: [] for k in ('t', 't_sim', 'qpos', 'phase', 'cmd_q', 'cmd_grip')}
        self.truth = {}

    def add(self, t, t_sim, qpos7, phase, cmd_q, cmd_grip, wrist_rgb=None, ext_rgb=None, truth=None):
        k = len(self.cols['t'])
        if self.images:
            if wrist_rgb is None or ext_rgb is None:
                raise ValueError(f'frame {k}: missing image (the real recorder never writes a frame without all inputs)')
            save_jpg(os.path.join(self.dir, 'wrist', f'{k:06d}.jpg'), wrist_rgb, self.size)
            save_jpg(os.path.join(self.dir, 'ext', f'{k:06d}.jpg'), ext_rgb, self.size)
        self.cols['t'].append(float(t)); self.cols['t_sim'].append(float(t_sim))
        self.cols['qpos'].append(np.asarray(qpos7, float)); self.cols['phase'].append(self.phases.index(phase))
        self.cols['cmd_q'].append(np.asarray(cmd_q, float)); self.cols['cmd_grip'].append(float(cmd_grip))
        for key, v in (truth or {}).items():
            self.truth.setdefault(key, []).append(np.asarray(v, float))
        return k

    def frames(self):
        return len(self.cols['t'])

    def close(self, labels):
        c = self.cols
        np.savez_compressed(os.path.join(self.dir, 'data.npz'), t=np.array(c['t'], np.float64),
                            t_sim=np.array(c['t_sim'], np.float64), qpos=np.array(c['qpos'], np.float64).reshape(-1, 7),
                            phase=np.array(c['phase'], np.int16), phases=np.array(self.phases),
                            cmd_q=np.array(c['cmd_q'], np.float64).reshape(-1, 6),
                            cmd_grip=np.array(c['cmd_grip'], np.float64))
        meta = {'name': self.name, 't0_wall': self.t0_wall, 'frames': len(c['t']),
                'seconds': round(c['t'][-1], 1) if c['t'] else 0, 'rate_hz': self.rate, 'image_size': list(self.size),
                'topics': self.topics, 'labels': labels, 'joints': JOINTS}
        tmp = os.path.join(self.dir, 'meta.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(meta, fh, indent=1)
        os.replace(tmp, os.path.join(self.dir, 'meta.json'))
        shutil.rmtree(self.final, ignore_errors=True)
        os.replace(self.dir, self.final); self.dir = self.final
        if self.truth:
            td = os.path.join(self.out, '_sim_truth'); os.makedirs(td, exist_ok=True)
            np.savez_compressed(os.path.join(td, self.name + '.npz'), **{k: np.array(v) for k, v in self.truth.items()})
        if self.images and c['t']:
            self.video()
        return meta

    def video(self, crf=30):
        """wrist | ext from the episode JPEGs (no extra render): H.264 with the system ffmpeg, else OpenCV mp4v."""
        vd = os.path.join(self.out, '_videos'); os.makedirs(vd, exist_ok=True)
        mp4 = os.path.join(vd, self.name + '.mp4')
        # -nostdin + stdin DEVNULL: smoke 12-08 hung 20 min here (ffmpeg read the tmux terminal from a background job)
        cmd = ['ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-framerate', str(self.rate), '-i', os.path.join(self.dir, 'wrist', '%06d.jpg'),
               '-framerate', str(self.rate), '-i', os.path.join(self.dir, 'ext', '%06d.jpg'), '-filter_complex', 'hstack=inputs=2',
               '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]
        try:
            if subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=600).returncode == 0:
                return mp4
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*'mp4v'), self.rate, (2 * self.size[0], self.size[1]))
        for k in range(len(self.cols['t'])):
            vw.write(np.hstack([cv2.imread(os.path.join(self.dir, cam, f'{k:06d}.jpg')) for cam in ('wrist', 'ext')]))
        vw.release()
        return mp4
