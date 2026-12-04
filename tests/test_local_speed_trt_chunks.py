from collections import Counter
from types import SimpleNamespace
import pytest,torch
from lightbackbone_stereo_yolo.foreground.speed_trt import TensorRTIDisp
from lightbackbone_stereo_yolo.roi import CropMetadata

@pytest.mark.parametrize('n',[0,24,25,49])
def test_actual_batch_chunks_keep_every_window_and_skip_zero(n):
    batches=[]
    def engine(**inputs):
        x=inputs['left'][:,0,0,0,None,None].expand(-1,56,56).clone()
        batches.append(len(x))
        return x,torch.ones_like(x,dtype=torch.bool),x.clone(),x.clone()
    head=TensorRTIDisp(engine,Counter())
    x=torch.arange(n,dtype=torch.float32).reshape(n,1,1,1)
    unit=torch.ones(n);size=unit*56
    crop=CropMetadata(unit,unit,size,unit,size,size,size,fixed_size=56)
    v=torch.ones(n,1,56,56,dtype=torch.bool)
    out=head(x,x,SimpleNamespace(p3=x,p4=x),crop,v,right_spatial_valid=v)
    assert torch.equal(out.residual[:,0,0],torch.arange(n,dtype=torch.float32))
    assert sum(batches)==n and all(0<b<=24 for b in batches)
