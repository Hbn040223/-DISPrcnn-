# Route B TensorRT 备份代码（2026-12-03）

源码基线为 [`0721592`](https://github.com/Hbn040223/-DISPrcnn-/commit/072159228ba42d9e77ae207f85c548501eb1ff0c)。复制该版本的 `src/`，再将下列两个代码块分别保存为备份目录的 `run.py` 和 `route_b_trt.py`。这两份是板测所用的完整新增代码。

备份布局为 `assets/`（`endpoint-2000.pt`、`yolo26n-seg.pt`、`best_r2.pt` 和 `kitti2015/`）、`packages/`（Ultralytics 8.4.225）及生成的 `engines/`。样例使用 KITTI Stereo 2015 的 `training/image_2` 和 `training/image_3`，相同帧号配对。权重的固定哈希由入口校验，板端依赖见[实测报告](ROUTE_B_TENSORRT_RESULTS_20261203.md)。

将完整基线提交 `072159228ba42d9e77ae207f85c548501eb1ff0c` 写入备份根目录的 `backup-source-commit.txt`。固定资产哈希如下。

| 文件 | SHA-256 |
| --- | --- |
| `endpoint-2000.pt` | `813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f` |
| `yolo26n-seg.pt` | `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f` |
| `best_r2.pt` | `dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095` |

## 复现

在备份目录用 Jetson 宿主 Python 运行。

```bash
python -B run.py --build --tensorrt both --precision fp16
python -B run.py --tensorrt both --precision fp16 --compare
```

`--tensorrt` 接受 `torch`、`front`、`idisp`、`both`。默认是 `torch`。构建和运行使用同一个 `--precision`。

- `front` 使用两个引擎。左侧引擎输出框候选、Mask 原型和用于立体匹配的骨干特征。右侧引擎处理右图骨干和两侧 StereoNeck。输入补边尺寸为 384×1248。
- `idisp` 使用一个引擎处理 56×56 的局部代价体、聚合和视差回归。单次动态 batch 为 1–24 个窗口，更多窗口按原顺序分批，所有窗口均参与计算。原图视差坐标恢复和交付沿用原流程。
- `--compare` 将所选模式与 PyTorch 交替运行。每帧预热 4 次，正式记录 12 次，记录端到端 P50/P95、三个 CUDA 阶段和输出差异。整帧从内存里的解码图开始，到 CPU 得到前景视差和有效性输出为止。对照 JSON 写在本目录。

单对图推理可以指定已校正的左右图和双目标定，输出实例 ID、RoI、原图像素单位视差、有效性和置信度。

```bash
python -B run.py --tensorrt both \
  --left assets/kitti2015/training/image_2/000005_10.png \
  --right assets/kitti2015/training/image_3/000005_10.png \
  --bf-px-m 384.38148 --cx-delta-px 0
```

本次引擎和构建日志位于 `engines/`。

## `run.py`

SHA-256 为 `7369618fdcf48ba25969c1c0bc8b1171bf1751359e07997fa97de1832ef2fabd`。

```python
"""Build and run the opt-in TensorRT implementation in this Route B backup."""
from argparse import ArgumentParser
from functools import wraps
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
FRAME_IDS = ('000004_10', '000005_10', '000058_10')
PADDED_HW = (384, 1248)
MODES = ('torch', 'front', 'idisp', 'both')


def summarize(samples):
    import numpy as np
    p50, p95 = np.percentile(samples, (50, 95))
    return dict(p50_ms=float(p50), p95_ms=float(p95), samples_ms=samples)


def match_outputs(reference, candidate, image_hw):
    import torch
    from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids, unique_group_matches
    from lightbackbone_stereo_yolo.training_metrics import _pairwise_iou

    ref_boxes, ref_result = reference
    new_boxes, new_result = candidate
    coordinates = [torch.tensor(data['boxes_original']).reshape(-1, 4) for data in (ref_boxes, new_boxes)]
    ious = _pairwise_iou(coordinates[1], coordinates[0])
    matches, _ = unique_group_matches(ious, new_boxes['source_classes'], ref_boxes['source_classes'])
    stats = dict(pytorch_instances=len(coordinates[0]), accelerated_instances=len(coordinates[1]),
                 matched_detection_boxes=len(matches), pytorch_delivered=len(ref_result.instance_ids),
                 accelerated_delivered=len(new_result.instance_ids))
    if matches:
        ref_indices, new_indices = zip(*matches.items())
        stats['min_matching_box_iou'] = float(ious[list(new_indices), list(ref_indices)].min())
        stats['max_matching_box_delta_px'] = float((coordinates[0][list(ref_indices)] -
                                                   coordinates[1][list(new_indices)]).abs().max())

    position = [{identity: index for index, identity in enumerate(result.instance_ids)}
                for result in (ref_result, new_result)]
    aligned = []
    for ref_index, new_index in matches.items():
        ref_id = ref_boxes['model_instance_ids'][ref_index]
        new_id = new_boxes['model_instance_ids'][new_index]
        if ref_id in position[0] and new_id in position[1]:
            aligned.append((position[0][ref_id], position[1][new_id]))
    stats['matched_disparity_instances'] = len(aligned)
    if aligned:
        ref_pos, new_pos = map(list, zip(*aligned))
        maps, masks = zip(*(project_foreground_grids(result.disparity_raw_px, result.foreground_valid,
            result.roi_geometry, image_hw) for result in (ref_result, new_result)))
        ref_valid, new_valid = masks[0][ref_pos], masks[1][new_pos]
        common = ref_valid & new_valid
        stats.update(valid_original_px=[int(masks[0].sum()), int(masks[1].sum())],
                     common_original_px=int(common.sum()), matching_mask_xor_px=int((ref_valid ^ new_valid).sum()))
        if common.any():
            delta = (maps[0][ref_pos] - maps[1][new_pos]).abs()[common]
            stats.update(disparity_mae_px=float(delta.mean()), disparity_p95_abs_px=float(torch.quantile(delta, .95)),
                         disparity_max_abs_px=float(delta.max()))
    return stats


def instrument(route, torch):
    stages = {}
    for name, module, method in (('left_front', route.frontend.shared, 'forward_left'),
                                 ('right_stereo', route.encoder, 'forward'), ('idisp', route.idisp, 'forward')):
        def measure(original, begin, end):
            @wraps(original)
            def run(*args, **kwargs):
                begin.record()
                result = original(*args, **kwargs)
                end.record()
                return result
            return run

        begin, end = stages[name] = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        setattr(module, method, measure(getattr(module, method), begin, end))
    return stages


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--tensorrt', choices=MODES, default='torch', help='choose engines for front, iDisp or both')
    parser.add_argument('--compare', action='store_true', help='alternate selected mode and PyTorch on three saved frames')
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--frames', nargs='+', choices=FRAME_IDS, default=FRAME_IDS)
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--warmups', type=int, default=4)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'assets/kitti2015')
    parser.add_argument('--left', type=Path, help='rectified left image for single-pair inference')
    parser.add_argument('--right', type=Path, help='rectified right image for single-pair inference')
    parser.add_argument('--bf-px-m', type=float)
    parser.add_argument('--cx-delta-px', type=float)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmups < 1:
        parser.error('rounds and warmups must be positive')
    pair_args = (args.left, args.right, args.bf_px_m, args.cx_delta_px)
    custom_pair = any(value is not None for value in pair_args)
    if custom_pair and (any(value is None for value in pair_args) or args.build or args.compare):
        parser.error('single-pair inference requires --left, --right, --bf-px-m and --cx-delta-px without build or compare')

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'packages')]
    for key, folder in {'YOLO_CONFIG_DIR': 'ultralytics', 'MPLCONFIGDIR': 'matplotlib', 'TORCH_HOME': 'torch',
                        'CUDA_CACHE_PATH': 'cuda', 'XDG_CACHE_HOME': 'xdg', 'TMPDIR': 'tmp'}.items():
        destination = ROOT / 'cache' / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(destination)
    os.environ['YOLO_AUTOINSTALL'] = 'false'

    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry, RectifiedCalibration, StereoFrame
    from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from route_b_trt import build_engine, configure, export_graphs

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    assets = ROOT / 'assets'
    candidate = assets / 'endpoint-2000.pt'
    if file_sha256(candidate) != '813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f':
        raise RuntimeError('unexpected RB1 checkpoint hash')

    def route():
        model = RouteB.from_weights(assets / 'yolo26n-seg.pt', assets / 'best_r2.pt', device, candidate)
        model.stereo_right_only = True
        model.mask_sampler = sample_candidate_masks
        return model

    front, idisp = args.tensorrt in ('front', 'both'), args.tensorrt in ('idisp', 'both')
    engine_dir = ROOT / 'engines'
    if args.build:
        model = route()
        specs = export_graphs(model, engine_dir, PADDED_HW)
        del model
        selected = ('left', 'stereo', 'idisp') if args.tensorrt in ('both', 'torch') else (
            ('left', 'stereo') if front else ('idisp',))
        for name in selected:
            build_engine(engine_dir, name, specs[name], args.precision)
        return

    def load_views(paths):
        views = []
        for path in paths:
            with Image.open(path) as image:
                views.append(torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1))
        hw = tuple(views[0].shape[-2:])
        return views, ImageGeometry(hw, hw, (1., 1.), (0., 0.))

    if custom_pair:
        views, geometry = load_views((args.left, args.right))
        model = route()
        if front or idisp:
            configure(model, engine_dir, PADDED_HW, args.precision, front, idisp)
        calibration = RectifiedCalibration(args.bf_px_m, args.cx_delta_px)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        frame = StereoFrame(args.left.stem, *views, calibration, perf_counter(), geometry)
        with torch.cuda.stream(stream):
            result = model.run(frame)
        if result.frame_status != 'complete':
            raise RuntimeError(result.frame_failure_reason)
        target = ROOT / f'{args.left.stem}-{args.tensorrt}-foreground.npz'
        with target.open('xb') as handle:
            np.savez_compressed(handle, disparity_raw_px=result.disparity_raw_px.numpy(),
                                foreground_valid=result.foreground_valid.numpy(), confidence=result.confidence.numpy(),
                                roi_windows=result.roi_geometry.windows.numpy(), instance_ids=np.array(result.instance_ids))
        print(target)
        return

    samples = {}
    for frame_id in args.frames:
        paths = [args.dataset_root / 'training' / side / f'{frame_id}.png' for side in ('image_2', 'image_3')]
        samples[frame_id] = load_views(paths)

    models = {}
    if args.compare or args.tensorrt == 'torch':
        models['torch'] = route()
    calls = None
    if front or idisp:
        models[args.tensorrt] = route()
        calls = configure(models[args.tensorrt], engine_dir, PADDED_HW, args.precision, front, idisp)

    markers = {name: instrument(model, torch) for name, model in models.items()}
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    timings = {key: {frame_id: [] for frame_id in samples} for key in models}
    stage_times = {key: {frame_id: {stage: [] for stage in markers[key]} for frame_id in samples} for key in models}
    observations = {key: {} for key in models}
    for iteration in range(-args.warmups, args.rounds):
        order = tuple(models) if iteration % 2 == 0 else tuple(reversed(models))
        for frame_id, (views, geometry) in samples.items():
            for name in order:
                torch.cuda.synchronize(device)
                started = perf_counter()
                frame = StereoFrame(frame_id, *views, RectifiedCalibration(384.38148, 0.), started, geometry)
                model = models[name]
                with torch.cuda.stream(stream):
                    result = model.run(frame)
                torch.cuda.synchronize(device)
                elapsed = (perf_counter() - started) * 1000
                if result.frame_status != 'complete':
                    raise RuntimeError(f'{name}/{frame_id}: {result.frame_failure_reason}')
                if iteration >= 0:
                    timings[name][frame_id].append(elapsed)
                    active_stages = stage_times[name][frame_id]
                    for stage, (begin, end) in markers[name].items():
                        if stage != 'idisp' or model.last_trace.get('window_shifts_raw_px'):
                            active_stages[stage].append(begin.elapsed_time(end))
                    observations[name][frame_id] = model.last_trace['candidates'], result
        if iteration == -1:
            print('Warmups complete', flush=True)

    report = dict(precision=args.precision, weights=next(iter(models.values())).weights_hashes,
                  source_commit=(ROOT / 'backup-source-commit.txt').read_text().strip(),
                  gpu=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
                  cuda_stream='dedicated non-default CUDA stream for both modes',
                  warmups=args.warmups, rounds=args.rounds, padded_hw=PADDED_HW, calls=calls, samples={})
    if front or idisp:
        import tensorrt
        engines = (('left', 'stereo') if front else ()) + (('idisp',) if idisp else ())
        report['tensorrt'] = tensorrt.__version__
        report['engines_sha256'] = {name: file_sha256(engine_dir / f'{name}-{args.precision}.plan') for name in engines}
    for name in models:
        report['samples'][name] = {frame_id: {**summarize(times), 'cuda_stages': {stage: summarize(values)
            for stage, values in stage_times[name][frame_id].items() if values}}
            for frame_id, times in timings[name].items()}
    if 'torch' in models and args.tensorrt != 'torch':
        report['comparisons'] = {frame_id: match_outputs(observations['torch'][frame_id],
            observations[args.tensorrt][frame_id], geometry.original_hw) for frame_id, (_, geometry) in samples.items()}
    target = ROOT / f'benchmark-{args.tensorrt}-{args.precision}-{args.rounds}.json'
    with target.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    for name, frames in report['samples'].items():
        print(name, {key: tuple(round(row[stat], 1) for stat in ('p50_ms', 'p95_ms')) for key, row in frames.items()})
    print(target)


if __name__ == '__main__':
    main()
```

## `route_b_trt.py`

SHA-256 为 `66a96cc6cdcc1bf3024e74f645d084a88e6a40612ab2d5da7ba7f23bc2f2e03c`。

```python
"""TensorRT export and execution for this isolated Route B copy."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

from lightbackbone_stereo_yolo.foreground.route_b import stereo_pyramid
from lightbackbone_stereo_yolo.lightstereo_encoder import PaddingMetadata, StereoFeaturePyramid
from lightbackbone_stereo_yolo.local_aggregation import AttentionPyramid
from lightbackbone_stereo_yolo.local_disparity import RoiDisparity, restore_absolute_disparity
from lightbackbone_stereo_yolo.roi import CropMetadata

FEATURES = ('s4', 's8', 's16', 's32')
PYRAMID = ('p2_left', 'p2_right', 'p3_left', 'p3_right', 'p4_left', 'p4_right')
MAX_ROIS = 24
TRTEXEC = '/usr/src/tensorrt/bin/trtexec'


class LeftGraph(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared = shared

    def forward(self, image):
        raw, features = self.shared.forward_left(image)
        predictions, prototypes = raw[0]
        return predictions, prototypes, *(features[key] for key in FEATURES)


class StereoGraph(nn.Module):
    def __init__(self, shared, neck, size):
        super().__init__()
        self.shared, self.neck, self.size = shared, neck, size

    def forward(self, right, s4, s8, s16):
        right_features = self.shared.forward_right(right)
        left = dict(s4=s4, s8=s8, s16=s16, s32=right_features["s32"])
        pyramid = stereo_pyramid(self.neck, left, right_features, self.size)
        return *(getattr(pyramid, key) for key in PYRAMID), pyramid.c5_right


class IDispGraph(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = deepcopy(head)
        self.head.temperature = FrozenTemperature(head.temperature().detach())

    def forward(self, left, right, p3, p4, left_valid, right_valid):
        unit = torch.ones_like(left[:, 0, 0, 0])
        size = unit * 56
        crop = CropMetadata(unit, unit, size, unit, size, size, size, fixed_size=56)
        result = self.head(left, right, AttentionPyramid(left, p3, p4), crop, left_valid,
                           right_spatial_valid=right_valid)
        return result.residual, result.valid, result.peak, result.entropy


class FrozenTemperature(nn.Module):
    def __init__(self, value):
        super().__init__()
        # TensorRT 10.3 cannot fuse the scalar Softplus with the dynamic cost volume.
        self.register_buffer('value', value.reshape(1))

    def forward(self):
        return self.value


def export_graphs(route, directory, hw):
    import onnx

    directory.mkdir(exist_ok=True)
    height, width = hw
    image = torch.zeros(1, 3, height, width, device=route.device)
    device = image.device
    left = LeftGraph(route.frontend.shared)
    stereo = StereoGraph(route.frontend.shared, route.encoder.neck, hw)
    idisp = IDispGraph(route.idisp)
    with torch.no_grad():
        left_features = left(image)[2:5]
    local_rois = tuple(torch.randn(2, 96, size, size, device=device) for size in (56, 56, 28, 14))
    local_valid = tuple(torch.ones(2, 1, 56, 56, dtype=torch.bool, device=device) for _ in range(2))
    specs = (
        ('left', left, (image,), ('image',), ('predictions', 'prototypes', *FEATURES)),
        ('stereo', stereo, (image, *left_features), ('right', *FEATURES[:3]), (*PYRAMID, 'right_s32')),
        ('idisp', idisp, (*local_rois, *local_valid), ('left', 'right', 'p3', 'p4', 'left_valid', 'right_valid'),
         ('residual', 'valid', 'peak', 'entropy')),
    )
    engine_specs = {}
    for name, module, inputs, ins, outs in specs:
        path = directory / f'{name}.onnx'
        if not path.is_file():
            axes = {key: {0: 'rois'} for key in (*ins, *outs)} if name == 'idisp' else None
            temporary = directory / f'{name}.tmp.onnx'
            with torch.no_grad():
                torch.onnx.export(module, inputs, str(temporary), opset_version=17, dynamo=False,
                                  input_names=ins, output_names=outs, dynamic_axes=axes)
            onnx.checker.check_model(str(temporary))
            temporary.replace(path)
        engine_specs[name] = {key: tuple(tensor.shape[1:]) for key, tensor in zip(ins, inputs, strict=True)}
    return engine_specs


def build_engine(directory, name, shapes, precision):
    target = directory / f'{name}-{precision}.plan'
    if target.exists():
        return
    temporary = directory / f'{name}-{precision}.tmp.plan'
    cmd = [TRTEXEC, f'--onnx={directory / (name + ".onnx")}', f'--saveEngine={temporary}',
           '--skipInference', '--noTF32', '--builderOptimizationLevel=0', '--avgTiming=1', '--memPoolSize=workspace:1024']
    if precision == 'fp16':
        cmd.append('--fp16')
    if name == 'idisp':
        for flag, count in (('minShapes', 1), ('optShapes', 8), ('maxShapes', MAX_ROIS)):
            signature = ','.join(f'{key}:' + 'x'.join(map(str, (count, *shape))) for key, shape in shapes.items())
            cmd.append(f'--{flag}={signature}')
    log = directory / f'{name}-{precision}.log'
    with log.open('w') as handle:
        process = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if process.returncode:
        raise RuntimeError(f'TensorRT build failed for {name}. See {log}')
    temporary.replace(target)
    print(f'Built {target.name}', flush=True)


class Plan:
    def __init__(self, path, output_names):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Could not load {path}')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f'Could not create TensorRT execution context for {path}')
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = output_names
        self.inputs = set(names) - set(output_names)
        types = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.BOOL: torch.bool}
        self.dtypes = {key: types[self.engine.get_tensor_dtype(key)] for key in names}
        for key in names:
            if self.engine.get_tensor_format(key) != trt.TensorFormat.LINEAR:
                raise RuntimeError(f'Unexpected layout for {key} in {path}')

    def __call__(self, **inputs):
        if set(inputs) != self.inputs:
            raise ValueError(f'TensorRT expected inputs {self.inputs}, got {set(inputs)}')
        bindings = {key: value.to(dtype=self.dtypes[key]).contiguous() for key, value in inputs.items()}
        for key, value in bindings.items():
            if not self.context.set_input_shape(key, tuple(value.shape)):
                raise ValueError(f'TensorRT input shape rejected for {key}: {tuple(value.shape)}')
        device = next(iter(inputs.values())).device
        for key in self.outputs:
            shape = tuple(self.context.get_tensor_shape(key))
            if min(shape) < 1:
                raise RuntimeError(f'TensorRT did not resolve the output shape for {key}: {shape}')
            bindings[key] = torch.empty(shape, dtype=self.dtypes[key], device=device)
        for key, value in bindings.items():
            if not self.context.set_tensor_address(key, value.data_ptr()):
                raise RuntimeError(f'Could not bind {key}')
        if not self.context.execute_async_v3(torch.cuda.current_stream(device).cuda_stream):
            raise RuntimeError('TensorRT enqueue failed')
        return tuple(bindings[key] for key in self.outputs)


class TensorRTStereo(nn.Module):
    def __init__(self, frontend, engine, size, calls):
        super().__init__()
        self.frontend, self.engine, self.size, self.calls = frontend, engine, size, calls

    def forward(self, left, right):
        h, w = right.shape[-2:]
        padded = F.pad(right, (0, (-w) % 32, 0, (-h) % 32), value=114. / 255.)
        if tuple(padded.shape[-2:]) != self.size:
            raise ValueError(f'TensorRT front end requires padded image size {self.size}; got {padded.shape[-2:]}')
        cached = self.frontend.pending_left
        self.frontend.pending_left = None
        values = self.engine(right=padded, **{key: cached[key] for key in FEATURES[:3]})
        self.calls['stereo'] += 1
        return StereoFeaturePyramid(*values[:6], cached['s32'], values[6], PaddingMetadata((h, w), self.size))


class TensorRTIDisp(nn.Module):
    def __init__(self, engine, calls):
        super().__init__()
        self.engine, self.calls = engine, calls

    def forward(self, left, right, attention, crop, spatial_valid, *, right_spatial_valid):
        if crop.fixed_size != 56:
            raise ValueError('TensorRT iDisp requires the fixed 56 grid')
        inputs = dict(left=left, right=right, p3=attention.p3, p4=attention.p4,
                      left_valid=spatial_valid, right_valid=right_spatial_valid)
        chunks = []
        for start in range(0, len(left), MAX_ROIS):
            chunks.append(self.engine(**{key: value[start:start+MAX_ROIS] for key, value in inputs.items()}))
            self.calls['idisp'] += 1
        residual, valid, peak, entropy = chunks[0] if len(chunks) == 1 else tuple(
            torch.cat(values) for values in zip(*chunks, strict=True))
        return RoiDisparity(residual, restore_absolute_disparity(residual, crop), valid, peak, entropy)


def configure(route, directory, hw, precision, front, idisp):
    calls = Counter()
    if front:
        left_engine = Plan(directory / f'left-{precision}.plan', ('predictions', 'prototypes', *FEATURES))
        stereo_engine = Plan(directory / f'stereo-{precision}.plan', (*PYRAMID, 'right_s32'))

        def forward_left(image):
            predictions, prototypes, *features = left_engine(image=image)
            calls['left'] += 1
            return ((predictions, prototypes), None), dict(zip(FEATURES, features, strict=True))

        route.frontend.shared.forward_left = forward_left
        route.encoder = TensorRTStereo(route.frontend, stereo_engine, hw, calls)
    if idisp:
        route.idisp = TensorRTIDisp(Plan(directory / f'idisp-{precision}.plan', ('residual', 'valid', 'peak', 'entropy')), calls)
    return calls
```
