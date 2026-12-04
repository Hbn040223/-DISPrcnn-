import torch
from torch import nn
from lightbackbone_stereo_yolo.foreground.speed_candidates import run_prefix, NeckLite
from lightbackbone_stereo_yolo.foreground.stereo_neck import StereoNeck

def test_trim_encoder_preserves_metadata_and_consumes_cache_once():
    from types import SimpleNamespace
    from unittest.mock import patch
    import pytest
    from lightbackbone_stereo_yolo.foreground.speed_candidates import TrimmedStereoEncoder
    from lightbackbone_stereo_yolo.foreground.route_b import stereo_pyramid
    neck = StereoNeck().eval()
    def features():
        return {k:torch.randn(1,c,h,w) for k,c,h,w in
                (('s4',64,16,24),('s8',128,8,12),('s16',128,4,6),('s32',128,2,3))}
    left,right=features(),features()
    front=SimpleNamespace(pending_left=left,shared=object())
    encoder=TrimmedStereoEncoder(front,neck)
    image=torch.ones(1,3,33,65)
    with torch.no_grad(), patch('lightbackbone_stereo_yolo.foreground.speed_candidates.run_prefix',return_value=right) as prefix:
        expected=stereo_pyramid(neck,left,right,(33,65))
        actual=encoder(image,image)
        assert actual.metadata == expected.metadata
        for key in ('p2_left','p2_right','p3_left','p4_left'):
            assert torch.equal(getattr(actual,key),getattr(expected,key))
        padded=prefix.call_args[0][1]
        assert padded.shape[-2:] == (64,96)
        assert padded[0,0,-1,-1].item() == pytest.approx(114./255.)
        assert front.pending_left is None
        with pytest.raises(RuntimeError): encoder(image,image)

def test_prefix_only_runs_seven_layers_and_retains_native_nodes():
    class Layer(nn.Module):
        f = -1
        def forward(self,x): return x+1
    class Shared:
        detector = type('Detector',(),{'model':nn.ModuleList([Layer() for _ in range(11)])})()
        @staticmethod
        def _input(module,current,saved): return current
    result = run_prefix(Shared(),torch.zeros(1))
    assert {k:v.item() for k,v in result.items()} == dict(s4=3.,s8=5.,s16=7.)

def test_neck_approximation_exact_for_separable_kernel_and_original_unchanged():
    torch.manual_seed(17)
    old = StereoNeck().eval()
    dw = torch.randn(96,9)
    pw = torch.randn(96,96)
    with torch.no_grad(): old.refine[2].weight.copy_((pw[:,:,None]*dw[None,:,:]).reshape(96,96,3,3))
    before = {k:v.clone() for k,v in old.state_dict().items()}
    new = NeckLite.from_neck(old).eval()
    effective = new.refine[3].weight[:,:,0,0,None] * new.refine[2].weight[:,0].flatten(1)[None]
    assert torch.allclose(effective.reshape_as(old.refine[2].weight),old.refine[2].weight,atol=2e-5,rtol=2e-5)
    features = dict(s4=torch.randn(2,64,16,24),s8=torch.randn(2,128,8,12),s16=torch.randn(2,128,4,6))
    with torch.no_grad(): a,b = old(features),new(features)
    assert a.shape == b.shape == (2,96,16,24)
    assert torch.allclose(a,b,atol=2e-4,rtol=2e-4)
    assert all(torch.equal(v,before[k]) for k,v in old.state_dict().items())
