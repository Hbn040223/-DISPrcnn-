"""New-experiment TRT build requests and integrity checks, not a TRT runtime.

No old engine is reused on filename alone. Actual loading/execution and buffer
ownership remain separate GPU checks; a valid receipt is not quality acceptance.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import shutil
from .speed_frame_probe import checked_output


INPUT_SHAPES = dict(left=(96,56,56), right=(96,56,56), p3=(96,28,28),
                    p4=(96,14,14), left_valid=(1,56,56), right_valid=(1,56,56))


@dataclass(frozen=True)
class IDispBuild:
    weights: dict
    sources: dict
    onnx_sha256: str
    device: dict
    precision: str
    opt_batch: int
    optimization_level: int

    def manifest(self):
        if self.precision not in ('fp32','fp16') or self.opt_batch not in (8,18) or self.optimization_level not in (0,3):
            raise ValueError('only preregistered P0 precision/profile/builder controls')
        if not self.weights or not self.sources or not {'gpu','compute','tensorrt','cuda','driver'} <= self.device.keys():
            raise ValueError('weight, source and device/runtime provenance required')
        for value in [self.onnx_sha256,*self.weights.values(),*self.sources.values()]:
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('SHA256 provenance required')
        return dict(schema='local-speed-idisp-build-v1', **asdict(self),
            shapes=INPUT_SHAPES, min_batch=1, max_batch=24,
            output_names=['residual','valid','peak','entropy'],
            no_tf32=True,workspace_mib=1024,avg_timing=1,
            input_types={k:'bool' if k.endswith('valid') else 'float32' for k in INPUT_SHAPES})


def engine_key(spec):
    return hashlib.sha256(json.dumps(spec.manifest(),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_chunks(count):
    if not isinstance(count,int) or isinstance(count,bool) or count < 0:
        raise ValueError('nonnegative actual window count required')
    return [(start,min(start+24,count)) for start in range(0,count,24)]


def prepare_build(root, target, onnx, spec, trtexec):
    """Emit a new request, never run the builder or overwrite an old run."""
    target=checked_output(root,target)
    key=engine_key(spec)
    if digest(onnx)!=spec.onnx_sha256:
        raise ValueError('ONNX differs from build spec')
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(onnx,target/'model.onnx')
    if digest(target/'model.onnx')!=spec.onnx_sha256:
        raise ValueError('ONNX changed during copy')
    command=[str(trtexec),f'--onnx={target / "model.onnx"}',f'--saveEngine={target / "model.plan"}',
        '--skipInference','--noTF32',f'--builderOptimizationLevel={spec.optimization_level}',
        '--avgTiming=1','--memPoolSize=workspace:1024',f'--timingCacheFile={target / "timing.cache"}']
    if spec.precision=='fp16': command.append('--fp16')
    for flag,count in (('minShapes',1),('optShapes',spec.opt_batch),('maxShapes',24)):
        signature=','.join(k+':'+'x'.join(map(str,(count,*shape))) for k,shape in INPUT_SHAPES.items())
        command.append('--'+flag+'='+signature)
    request=dict(engine_key=key,spec=spec.manifest(),command=command,run_builder=False,
                 validation='integrity only; runtime and quality checks still required')
    (target/'build-request.json').write_text(json.dumps(request,indent=2)+'\n')
    return request


def seal_engine(root, directory, spec):
    """Record integrity after a successful external build; no deserialization claim."""
    directory=checked_output(root,directory)
    request=json.loads((directory/'build-request.json').read_text())
    if request['engine_key']!=engine_key(spec) or digest(directory/'model.onnx')!=spec.onnx_sha256:
        raise ValueError('build request or ONNX differs')
    if not (directory/'model.plan').is_file() or not (directory/'model.plan').stat().st_size:
        raise ValueError('nonempty built engine required')
    receipt=dict(engine_key=engine_key(spec),engine_sha256=digest(directory/'model.plan'),
                 onnx_sha256=spec.onnx_sha256,runtime_validated=False,quality_accepted=False)
    with (directory/'engine-manifest.json').open('x') as handle:
        handle.write(json.dumps(receipt,indent=2)+'\n')
    return receipt


def validate_engine(directory, spec):
    directory=Path(directory)
    try:
        receipt=json.loads((directory/'engine-manifest.json').read_text())
        valid=(receipt['engine_key']==engine_key(spec)
            and receipt['onnx_sha256']==spec.onnx_sha256
            and digest(directory/'model.onnx')==spec.onnx_sha256
            and digest(directory/'model.plan')==receipt['engine_sha256'])
        return dict(reusable=valid,reason='integrity verified; runtime validation required' if valid else 'manifest or content mismatch')
    except (OSError,ValueError,KeyError):
        return dict(reusable=False,reason='missing or invalid manifest/artifact')
