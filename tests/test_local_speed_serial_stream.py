from contextlib import contextmanager
from types import SimpleNamespace
import pytest,torch
from lightbackbone_stereo_yolo.foreground.speed_serial_stream import use_serial_cuda_stream

def test_stream_dependencies_and_error_restoration(monkeypatch):
    calls=[]
    caller=SimpleNamespace(wait_stream=lambda stream:calls.append('caller-wait'))
    side=SimpleNamespace(wait_stream=lambda stream:calls.append('side-wait'),synchronize=lambda:calls.append('complete'))
    current=[caller]
    @contextmanager
    def context(stream):
        old=current[0];current[0]=stream
        try:yield
        finally:current[0]=old
    monkeypatch.setattr(torch.cuda,'Stream',lambda **kwargs:side)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda device=None:current[0])
    monkeypatch.setattr(torch.cuda,'stream',context)
    def original(frame,**kwargs):
        assert current[0] is side
        if frame=='error':raise RuntimeError('test')
        return frame
    route=SimpleNamespace(device=torch.device('cuda:0'),run=original)
    use_serial_cuda_stream(route)
    assert route.run('output')=='output' and current[0] is caller
    with pytest.raises(RuntimeError):route.run('error')
    assert current[0] is caller
    assert calls==['side-wait','complete','caller-wait']*2
