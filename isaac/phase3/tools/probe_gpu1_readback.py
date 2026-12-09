"""GPU 1 (RTX PRO 6000) black-render probe (re-check 12-08): one scene, one frame, three readback paths.
    (a) host annotator  rep.AnnotatorRegistry.get_annotator('rgb')                 -> get_data()
    (b) device annotator get_annotator('rgb', device='cuda')                        -> get_data() -> numpy
    (c) viewport capture omni.kit.viewport.utility.capture_viewport_to_file         -> PNG
Run from phase1/:  LOG=out/probe_gpu1/probe.log ./run.sh tools/probe_gpu1_readback.py   (GPU=1 default)
Writes out/probe_gpu1/{a_host,b_cuda,c_viewport}.png and probe.json (mean RGB per path)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import common

cfg = common.load_cfg('v0_real')
app = common.start_app(cfg, 640, 480)
import omni.usd
import omni.replicator.core as rep
from PIL import Image
OUT = os.path.join(common.OUT, 'probe_gpu1'); os.makedirs(OUT, exist_ok=True)
res = {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), 'render_mode': cfg['render']['mode']}
ctx = omni.usd.get_context(); ctx.open_stage(os.path.join(common.OUT, 'v0_real', 'refuel_scene.usd'))
world = common.make_world(cfg); world.reset()
cam = '/World/side_cam'
rp = rep.create.render_product(cam, (640, 480))
a_host = rep.AnnotatorRegistry.get_annotator('rgb'); a_host.attach([rp])
try:
    a_cuda = rep.AnnotatorRegistry.get_annotator('rgb', device='cuda'); a_cuda.attach([rp])
except Exception as e:
    a_cuda = None; res['b_cuda_error'] = repr(e)
for _ in range(cfg['render']['warmup_frames']):
    world.step(render=True)


def save(name, img):
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[-1] == 4: img = img[..., :3]
    Image.fromarray(img.astype(np.uint8)).save(os.path.join(OUT, f'{name}.png'))
    res[name] = {'shape': list(img.shape), 'mean_rgb': img.reshape(-1, img.shape[-1]).mean(0).round(2).tolist()}


try:
    save('a_host', a_host.get_data())
except Exception as e:
    res['a_host_error'] = repr(e)
if a_cuda is not None:
    try:
        d = a_cuda.get_data()
        arr = d.numpy() if hasattr(d, 'numpy') else (d.cpu().numpy() if hasattr(d, 'cpu') else np.asarray(d))
        save('b_cuda', arr)
    except Exception as e:
        res['b_cuda_error'] = repr(e)
try:
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    vp = get_active_viewport()
    if vp is None:
        res['c_viewport_error'] = 'no active viewport in this experience'
    else:
        vp.camera_path = cam
        for _ in range(20): world.step(render=True)
        path = os.path.join(OUT, 'c_viewport.png')
        capture_viewport_to_file(vp, path)
        for _ in range(10): app.update()
        if os.path.exists(path):
            img = np.asarray(Image.open(path).convert('RGB'))
            res['c_viewport'] = {'shape': list(img.shape), 'mean_rgb': img.reshape(-1, 3).mean(0).round(2).tolist()}
        else:
            res['c_viewport_error'] = 'file not written'
except Exception as e:
    res['c_viewport_error'] = repr(e)
json.dump(res, open(os.path.join(OUT, 'probe.json'), 'w'), indent=1)
print('[probe]', json.dumps(res), flush=True)
app.close()
