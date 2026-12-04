from types import SimpleNamespace
import torch
from lightbackbone_stereo_yolo.foreground.stereo_neck import StereoNeck
from lightbackbone_stereo_yolo.foreground.speed_trt import StereoGraph

def test_exported_stereo_only_returns_consumed_real_features(monkeypatch):
    import lightbackbone_stereo_yolo.foreground.speed_candidates as candidates
    torch.set_num_threads(2)
    neck=StereoNeck().eval()
    left={k:torch.randn(1,c,h,w) for k,c,h,w in [('s4',64,16,24),('s8',128,8,12),('s16',128,4,6)]}
    right={k:torch.randn_like(v) for k,v in left.items()}
    monkeypatch.setattr(candidates,'run_prefix',lambda shared,image:right)
    graph=StereoGraph(SimpleNamespace(),neck,(64,96))
    with torch.no_grad():
        actual=graph(torch.zeros(1,3,64,96),*left.values())
        merged=neck({k:torch.cat((left[k],right[k]),0) for k in left})
    assert len(actual)==4
    assert torch.equal(actual[0],merged[:1]) and torch.equal(actual[1],merged[1:])
    assert torch.equal(actual[2],torch.nn.functional.avg_pool2d(merged[:1],2))
    assert torch.equal(actual[3],torch.nn.functional.avg_pool2d(merged[:1],4))
