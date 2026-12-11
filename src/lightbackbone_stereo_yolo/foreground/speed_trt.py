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
PYRAMID = ('p2_left', 'p2_right', 'p3_left', 'p4_left')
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
        from .speed_candidates import run_prefix
        r=run_prefix(self.shared,right)
        left=dict(s4=s4,s8=s8,s16=s16)
        encoded=self.neck({k:torch.cat((left[k],r[k]),0) for k in left})
        return encoded[:1],encoded[1:],F.avg_pool2d(encoded[:1],2),F.avg_pool2d(encoded[:1],4)

class IDispGraph(nn.Module):
    def __init__(self, head, grid_size=56, entropy_fp32=False):
        super().__init__()
        if grid_size not in (48,56): raise ValueError("supported grids: 48 or 56")
        self.grid_size = grid_size
        self.head = deepcopy(head)
        if entropy_fp32: self.head.entropy_fp32 = True
        self.head.temperature = FrozenTemperature(head.temperature().detach())

    def forward(self, left, right, p3, p4, left_valid, right_valid):
        unit = torch.ones_like(left[:, 0, 0, 0])
        size = unit * self.grid_size
        crop = CropMetadata(unit, unit, size, unit, size, size, size, fixed_size=self.grid_size)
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


def export_graphs(route, directory, hw, *, grid_size=None, entropy_fp32=False):
    grid_size = grid_size or getattr(route, "grid_size", 56)
    if grid_size not in (48,56): raise ValueError("supported grids: 48 or 56")
    import onnx

    directory.mkdir(exist_ok=True)
    height, width = hw
    image = torch.zeros(1, 3, height, width, device=route.device)
    device = image.device
    left = LeftGraph(route.frontend.shared)
    stereo = StereoGraph(route.frontend.shared, route.encoder.neck, hw)
    idisp = IDispGraph(route.idisp, grid_size, entropy_fp32)
    with torch.no_grad():
        left_features = left(image)[2:5]
    local_rois = tuple(torch.randn(2, 96, size, size, device=device) for size in (grid_size, grid_size, grid_size//2, grid_size//4))
    local_valid = tuple(torch.ones(2, 1, grid_size, grid_size, dtype=torch.bool, device=device) for _ in range(2))
    specs = (
        ('left', left, (image,), ('image',), ('predictions', 'prototypes', *FEATURES)),
        ('stereo', stereo, (image, *left_features), ('right', *FEATURES[:3]), tuple(PYRAMID)),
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
                torch.onnx.export(module, inputs, str(temporary), opset_version=17,
                                  input_names=ins, output_names=outs, dynamic_axes=axes)
            onnx.checker.check_model(str(temporary))
            temporary.replace(path)
        engine_specs[name] = {key: tuple(tensor.shape[1:]) for key, tensor in zip(ins, inputs)}
    return engine_specs


BUILD_OPT=8
BUILD_LEVEL=0

def build_engine(directory,name,shapes,precision, *, policy=None):
    import tensorrt as trt
    import hashlib,json
    target=directory/f'{name}-{precision}.plan'
    if target.exists():raise RuntimeError('refusing filename-only cached engine reuse')
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger);network=builder.create_network(0);parser=trt.OnnxParser(network,logger)
    onnx=directory/(name+'.onnx')
    if not parser.parse(onnx.read_bytes()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    from .trt_build_policy import BuildPolicy
    policy = policy or BuildPolicy(builder_level=BUILD_LEVEL, opt_batch=BUILD_OPT)
    config=builder.create_builder_config();policy.apply_to(config,trt)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1024*1024*1024)
    if precision=='fp16':config.set_flag(trt.BuilderFlag.FP16)
    if name=='idisp':
        profile=builder.create_optimization_profile()
        for key,shape in shapes.items():profile.set_shape(key,(1,*shape),(policy.opt_batch,*shape),(24,*shape))
        config.add_optimization_profile(profile)
    config.set_timing_cache(config.create_timing_cache(b''),False)
    serialized=builder.build_serialized_network(network,config)
    if serialized is None:raise RuntimeError('TensorRT build failed')
    target.write_bytes(bytes(serialized))
    (directory/f'{name}-{precision}-timing.cache').write_bytes(bytes(config.get_timing_cache().serialize()))
    runtime=trt.Runtime(logger)
    engine=runtime.deserialize_cuda_engine(bytes(serialized))
    receipt=dict(schema='isolated-server-trt-v1',name=name,precision=precision,opt_batch=policy.opt_batch,
        builder_level=policy.builder_level,tf32=policy.tf32,build_policy=policy.identity(),onnx_sha256=hashlib.sha256(onnx.read_bytes()).hexdigest(),
        engine_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),tensorrt=trt.__version__,
        gpu=torch.cuda.get_device_name(),compute=torch.cuda.get_device_capability(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),shapes=shapes,profile_id=0,
        quality_accepted=False)
    (directory/f'{name}-{precision}-manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (directory/f'{name}-{precision}-layers.json').write_text(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    del engine
    del runtime

class Plan:
    def __init__(self, path, output_names):
        import tensorrt as trt
        import hashlib,json,threading
        receipt=json.loads(path.with_name(path.stem+'-manifest.json').read_text())
        if receipt['tensorrt']!=trt.__version__:
            raise ValueError('engine TensorRT version differs')
        if receipt['engine_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('engine hash differs')
        if receipt['source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise ValueError('TRT source differs')
        if receipt['gpu']!=torch.cuda.get_device_name() or tuple(receipt['compute'])!=torch.cuda.get_device_capability():
            raise ValueError('engine device differs')
        self.guard=threading.Lock()
        self.previous=None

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
        with self.guard:
            if self.previous is not None:self.previous.synchronize()
            values=self._enqueue(**inputs)
            self.previous=torch.cuda.Event();self.previous.record()
            return values

    def _enqueue(self, **inputs):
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
        from .speed_candidates import MatchingPyramid
        return MatchingPyramid(*values, PaddingMetadata((h, w), self.size))


class TensorRTIDisp(nn.Module):
    def __init__(self, engine, calls, grid_size=56):
        if grid_size not in (48,56): raise ValueError("supported grids: 48 or 56")
        self.grid_size = grid_size
        super().__init__()
        self.engine, self.calls = engine, calls

    def forward(self, left, right, attention, crop, spatial_valid, *, right_spatial_valid):
        if crop.fixed_size != self.grid_size:
            raise ValueError('TensorRT iDisp grid differs from configured engine')
        if len(left)==0:
            z=left.new_empty((0,self.grid_size,self.grid_size))
            return RoiDisparity(z,z,z.bool(),z,z)
        inputs = dict(left=left, right=right, p3=attention.p3, p4=attention.p4,
                      left_valid=spatial_valid, right_valid=right_spatial_valid)
        chunks = []
        for start in range(0, len(left), MAX_ROIS):
            chunks.append(self.engine(**{key: value[start:start+MAX_ROIS] for key, value in inputs.items()}))
            self.calls['idisp'] += 1
        residual, valid, peak, entropy = chunks[0] if len(chunks) == 1 else tuple(
            torch.cat(values) for values in zip(*chunks))
        return RoiDisparity(residual, restore_absolute_disparity(residual, crop), valid, peak, entropy)


def configure(route, directory, hw, precision, front, idisp):
    grid_size = getattr(route, "grid_size", 56)
    calls = Counter()
    import json
    for name in (('left','stereo') if front else ()) + (('idisp',) if idisp else ()):
        receipt=json.loads((directory/f'{name}-{precision}-manifest.json').read_text())
        if receipt.get('provenance',{}).get('weights')!=route.weights_hashes:
            raise ValueError('engine weights differ from this route')
    if front:
        left_engine = Plan(directory / f'left-{precision}.plan', ('predictions', 'prototypes', *FEATURES))
        stereo_engine = Plan(directory / f'stereo-{precision}.plan', tuple(PYRAMID))

        def forward_left(image):
            predictions, prototypes, *features = left_engine(image=image)
            calls['left'] += 1
            return ((predictions, prototypes), None), dict(zip(FEATURES, features))

        route.frontend.shared.forward_left = forward_left
        route.encoder = TensorRTStereo(route.frontend, stereo_engine, hw, calls)
    if idisp:
        route.idisp = TensorRTIDisp(Plan(directory / f'idisp-{precision}.plan', ('residual', 'valid', 'peak', 'entropy')), calls, grid_size=grid_size)
    return calls



