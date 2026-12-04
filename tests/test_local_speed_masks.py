import torch
from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
from lightbackbone_stereo_yolo.foreground.speed_masks import sample_grouped_masks
from lightbackbone_stereo_yolo.foreground.official_frontend import CompactMask
from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry,RoiGeometry

def test_grouped_masks_keep_exact_edges_missing_masks_and_window_order(monkeypatch):
    g=ImageGeometry((32,48),(32,64),(1.,1.),(0.,0.))
    a=CompactMask(torch.rand(8,12)>.5,(3,4,15,12),g)
    b=CompactMask(torch.rand(4,6)>.5,(10,2,16,6),g)
    masks=[a,None,b,a,b]
    grid=RoiGeometry(torch.tensor([[-2.,0.,-1.,20.,15.],[0.,0.,0.,48.,32.],[9.,1.,1.,8.,6.],[3.,3.,4.,12.,8.],[10.,9.,2.,6.,4.]]),(17,19))
    expected=sample_candidate_masks(masks,grid)
    original=torch.nn.functional.grid_sample;calls=[]
    def sample(*args,**kwargs):
        calls.append(len(args[0]));return original(*args,**kwargs)
    monkeypatch.setattr(torch.nn.functional,'grid_sample',sample)
    actual=sample_grouped_masks(masks,grid)
    assert torch.equal(actual,expected)
    assert sorted(calls)==[2,2]
