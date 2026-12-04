import pytest
import torch
from lightbackbone_stereo_yolo.foreground.speed_bank import select_bank

def bank():
    n=3
    return dict(provenance={'kind':'real_roi_features','source_frame':'example'},
        left=torch.zeros(n,96,56,56),right=torch.zeros(n,96,56,56),
        p3=torch.zeros(n,96,28,28),p4=torch.zeros(n,96,14,14),
        spatial_valid=torch.ones(n,1,56,56,dtype=torch.bool),
        right_spatial_valid=torch.ones(n,1,56,56,dtype=torch.bool),
        crop={k:torch.ones(n)*56 for k in ('c_l','c_r','c','y0','h_crop','w_roi','h_roi')})

def test_real_bank_prefix_keeps_masks_and_geometry():
    b=bank()
    x,crop,valid,right=select_bank(b,2,torch.device('cpu'))
    assert x[0].shape==(2,96,56,56)
    assert crop.fixed_size==56
    assert torch.equal(crop.c,b['crop']['c'][:2])
    assert torch.equal(valid,b['spatial_valid'][:2])
    assert torch.equal(right,b['right_spatial_valid'][:2])

def test_cannot_fabricate_windows_or_provenance():
    b=bank()
    with pytest.raises(ValueError): select_bank(b,18,torch.device('cpu'))
    b['provenance']['kind']='synthetic'
    with pytest.raises(ValueError): select_bank(b,1,torch.device('cpu'))

def test_mismatched_spatial_shape_rejected():
    b=bank()
    b['right']=b['right'][:,:,:55]
    with pytest.raises(ValueError): select_bank(b,2,torch.device('cpu'))
