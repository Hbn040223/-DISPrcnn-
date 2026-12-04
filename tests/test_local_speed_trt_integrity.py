import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
from lightbackbone_stereo_yolo.foreground import speed_trt

def test_runtime_requires_matching_receipt_and_initializes_context_guard(tmp_path,monkeypatch):
    class Logger:
        WARNING=1
        def __init__(self,*args):pass
    engine=SimpleNamespace(num_io_tensors=0,create_execution_context=lambda:object())
    fake=SimpleNamespace(__version__='10.3.0',Logger=Logger,
        Runtime=lambda logger:SimpleNamespace(deserialize_cuda_engine=lambda data:engine),
        DataType=SimpleNamespace(FLOAT=0,HALF=1,BOOL=2))
    monkeypatch.setitem(sys.modules,'tensorrt',fake)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture GPU')
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda:(8,9))
    path=tmp_path/'left-fp32.plan';path.write_bytes(b'fixture only')
    receipt=dict(tensorrt='10.3.0',engine_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(speed_trt.__file__).read_bytes()).hexdigest(),gpu='fixture GPU',compute=[8,9])
    metadata=tmp_path/'left-fp32-manifest.json';metadata.write_text(json.dumps(receipt))
    plan=speed_trt.Plan(path,())
    assert plan.previous is None and plan.guard is not None
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):speed_trt.Plan(path,())
