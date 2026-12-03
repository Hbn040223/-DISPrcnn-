"""Batching metadata must preserve the original nearest-sampling pixel decisions."""
import torch
from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry,RoiGeometry
from lightbackbone_stereo_yolo.foreground.official_frontend import CompactMask
from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks


def test_metadata_batch_is_exact_for_edge_empty_variable_shape_and_broadcast_grid():
    g=ImageGeometry((37,83),(64,96),(1.,1.),(0.,0.))
    generator=torch.Generator().manual_seed(31)
    masks=[CompactMask(torch.rand(20,31,generator=generator)>.3,(0,3,31,23),g),
           CompactMask(torch.rand(34,13,generator=generator)>.6,(70,0,83,34),g),
           CompactMask(torch.empty(0,0,dtype=torch.bool),(0,0,0,0),g),None]
    grid=RoiGeometry(torch.tensor([[-9.,-25.,-3.,100.,55.]]),(56,56))
    expected=torch.stack([m.sample(grid)[0] if m is not None else torch.zeros(56,56,dtype=torch.bool) for m in masks])
    assert torch.equal(sample_candidate_masks(masks,grid),expected)
    windows=torch.tensor([[0.,-10.,0.,83.,37.],[68.,61.,0.,15.,37.],[-2.,-3.,-1.,55.5,38.],[1.,1.,1.,20.,20.]])
    grid=RoiGeometry(windows,(56,56))
    expected=torch.stack([m.sample(grid.select(i))[0] if m is not None else torch.zeros(56,56,dtype=torch.bool) for i,m in enumerate(masks)])
    assert torch.equal(sample_candidate_masks(masks,grid),expected)


def test_metadata_batch_matches_resized_and_padded_mask_coordinates():
    g=ImageGeometry((20,40),(16,32),(.5,.5),(2.,1.))
    mask=CompactMask(torch.eye(10,dtype=torch.bool),(4,2,14,12),g)
    grid=RoiGeometry(torch.tensor([[.5,-2.,0.,30.5,20.]]),(17,29))
    assert torch.equal(sample_candidate_masks([mask],grid),mask.sample(grid))
