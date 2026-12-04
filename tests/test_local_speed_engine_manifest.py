from dataclasses import replace
import json
import pytest
from lightbackbone_stereo_yolo.foreground.speed_engine_manifest import (
    IDispBuild, engine_key, prepare_build, seal_engine, validate_engine, window_chunks)


def spec():
    return IDispBuild(weights={'b1':'a'*64}, sources={'graph.py':'b'*64}, onnx_sha256='c'*64,
        device={'gpu':'Orin NX','compute':'8.7','tensorrt':'10.3','cuda':'12.6','driver':'example'},
        precision='fp32',opt_batch=8,optimization_level=0)


def test_every_build_dependency_invalidates_cache():
    base=spec()
    candidates=[replace(base,opt_batch=18),replace(base,optimization_level=3),replace(base,precision='fp16'),
        replace(base,weights={'b1':'d'*64}),replace(base,sources={'graph.py':'e'*64}),
        replace(base,onnx_sha256='f'*64),replace(base,device={**base.device,'tensorrt':'different'})]
    assert len({engine_key(base),*(engine_key(x) for x in candidates)})==len(candidates)+1


def test_manifest_rejects_stale_or_corrupted_plan(tmp_path):
    import hashlib
    root=tmp_path/'new'
    onnx=tmp_path/'source.onnx'
    onnx.write_bytes(b'diagnostic test fixture, not an actual ONNX')
    build=replace(spec(),onnx_sha256=hashlib.sha256(onnx.read_bytes()).hexdigest(),opt_batch=18)
    target=root/'outputs/local-speed-20261204/trt-opt18'
    request=prepare_build(root,target,onnx,build,'/usr/src/tensorrt/bin/trtexec')
    assert '--noTF32' in request['command']
    assert any(x.startswith('--optShapes=left:18x96x56x56') for x in request['command'])
    assert not validate_engine(target,build)['reusable']
    (target/'model.plan').write_bytes(b'fixture plan, not a deserialized TRT engine')
    seal_engine(root,target,build)
    assert validate_engine(target,build)['reusable']
    assert not validate_engine(target,replace(build,opt_batch=8))['reusable']
    (target/'model.plan').write_bytes(b'corrupted')
    assert not validate_engine(target,build)['reusable']
    with pytest.raises(FileExistsError): prepare_build(root,target,onnx,build,'/trtexec')
    with pytest.raises(ValueError): prepare_build(root,tmp_path/'old',onnx,build,'/trtexec')


@pytest.mark.parametrize('count,expected',[(0,[]),(18,[(0,18)]),(24,[(0,24)]),(25,[(0,24),(24,25)]),(49,[(0,24),(24,48),(48,49)])])
def test_chunks_retain_actual_windows_without_padding_or_zero_enqueue(count,expected):
    assert window_chunks(count)==expected
    assert [i for start,stop in window_chunks(count) for i in range(start,stop)]==list(range(count))
