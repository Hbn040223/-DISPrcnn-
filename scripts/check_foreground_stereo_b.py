"""RB0: actual official fused predict versus explicit split on frozen images."""
from pathlib import Path
import argparse
import json
import os
import sys
from copy import deepcopy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def flatten(value, prefix=''):
    import torch
    if isinstance(value, torch.Tensor):
        return {prefix: value}
    out = {}
    pairs = sorted(value.items()) if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else []
    for key, item in pairs:
        out.update(flatten(item, prefix + '/' + str(key)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.relative_to((ROOT / 'outputs/foreground-stereo-route-b-20261203').resolve())
    out.mkdir(parents=True, exist_ok=False)
    os.environ['YOLO_CONFIG_DIR'] = str(out / 'cache/ultralytics')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO, __version__
    from lightbackbone_stereo_yolo.foreground.shared_encoder import SharedDetectionEncoder, state_digest
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256
    assert __version__ == '8.4.225'
    assert file_sha256(a.weights) == '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f'
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    model = YOLO(str(a.weights))
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    cases = [(r['dataset'] + ':' + r['canonical_frame_id'], r['left']) for r in rows]
    split = None
    results = []
    with torch.inference_mode():
        for identity, path in cases + [('synthetic:blank', None), ('synthetic:edges', None)]:
            rgb = np.asarray(Image.open(path).convert('RGB')) if path else np.zeros((375, 1242, 3), np.uint8)
            if identity == 'synthetic:edges':
                rgb[:, :16] = 255
                rgb[-16:, :] = 255
            image, geometry = prepare_official_tensor(rgb, 'native')
            image = image.to(device)
            expected = model.predict(image, imgsz=tuple(image.shape[-2:]), device='cuda:0', nms=False,
                conf=.25, max_det=300, classes=[0,1,2,3,5,7], retina_masks=False, rect=False, save=False, verbose=False)[0]
            if split is None:
                split = SharedDetectionEncoder(deepcopy(model.predictor.model.model))
                before = state_digest(split)
            original = model.predictor.model.model(image)
            actual, features = split.forward_left(image)
            left_flat, right_flat = flatten(original), flatten(actual)
            assert left_flat.keys() == right_flat.keys()
            max_diff = 0.
            for name, value in left_flat.items():
                torch.testing.assert_close(value, right_flat[name], atol=1e-5, rtol=1e-4)
                max_diff = max(max_diff, float((value - right_flat[name]).abs().max()))
            # Reuse the same official postprocessor, not a private approximation.
            post = model.predictor.postprocess(actual, image, [image[0].permute(1,2,0).cpu().numpy()])[0]
            torch.testing.assert_close(expected.boxes.data, post.boxes.data, atol=1e-5, rtol=1e-4)
            mask_exact = expected.masks is None and post.masks is None
            if expected.masks is not None:
                mask_exact = torch.equal(expected.masks.data, post.masks.data)
            assert mask_exact
            # Right graph sentinel: any neck execution fails immediately.
            def forbidden(*args):
                raise RuntimeError('right detector neck executed')
            handle = split.detector.model[11].register_forward_pre_hook(forbidden)
            split.train()
            split.forward_right(image)
            handle.remove()
            result = dict(identity=identity, raw_max_abs=max_diff, boxes=len(post.boxes), masks_exact=mask_exact,
                          nodes=split.node_manifest(features), right_neck_head_executed=False)
            results.append(result)
            print('RB0', identity, len(post.boxes), max_diff, flush=True)
    after = state_digest(split)
    assert before == after
    report = dict(passed=True, real_frames=len(rows), synthetic_frames=2, detector_before=before, detector_after=after,
                  frozen_parameters_and_bn_unchanged=True, weights_sha256=file_sha256(a.weights),
                  official_version=__version__, precision='fp32', nms=False, rows=results)
    (out / 'zero-step-parity.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
