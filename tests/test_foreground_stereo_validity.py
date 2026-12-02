"""Geometric correspondence support must remain separate from foreground and 10m admission."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_shifted_right_crop_keeps_real_offset_when_left_edge_clamps():
    from lightbackbone_stereo_yolo.foreground.local_adapter import make_local_crop, crop_geometry, grid_centres
    crop = make_local_crop(torch.tensor([[0., 0., 8., 4.]]), torch.tensor([6.]), (4, 16), margin=0., grid_size=2)
    assert crop.c_l.item() == 0.
    assert crop.c_r.item() == -6.
    assert (crop.c_l - crop.c_r).item() == 6.
    left, right = grid_centres(crop_geometry(crop))
    assert left[0, 0, :, 0].tolist() == [2., 6.]
    assert right[0, 0, :, 0].tolist() == [-4., 0.]


def test_unobservable_right_correspondence_is_invalid_despite_model_has_match():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry, RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.local_adapter import local_matching_validity
    geometry = RoiGeometry(torch.tensor([[0., -6., 0., 8., 4.]]), (1, 2))
    disparity = torch.full((1, 1, 2), 6.)
    valid = local_matching_validity(disparity, torch.ones_like(disparity, dtype=torch.bool),
        torch.ones_like(disparity, dtype=torch.bool), geometry, (4, 16), RectifiedCalibration(80.))
    assert valid.tolist() == [[[False, True]]]


def test_foreground_filter_does_not_cut_far_side_of_an_admitted_crossing_instance():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry, RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.local_adapter import local_matching_validity
    geometry = RoiGeometry(torch.tensor([[40., 20., 0., 20., 4.]]), (1, 2))
    disparity = torch.tensor([[[20., 5.]]])  # 5m and 20m, both observable.
    yes = torch.ones_like(disparity, dtype=torch.bool)
    assert local_matching_validity(disparity, yes, yes, geometry, (4, 100), RectifiedCalibration(100.)).all()
    assert not local_matching_validity(disparity, yes, ~yes, geometry, (4, 100), RectifiedCalibration(100.)).any()


def test_gt_outside_residual_support_is_a_search_coverage_failure():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    from lightbackbone_stereo_yolo.foreground.local_adapter import gt_search_support
    geometry = RoiGeometry(torch.tensor([[40., 20., 0., 112., 56.]]), (1, 56))
    gt = torch.full((1, 1, 56), 60.)  # (60-20)/2 = 20 bins, beyond 16.
    assert not gt_search_support(gt, geometry, 16).any()
    assert gt_search_support(torch.full_like(gt, 50.), geometry, 16).all()
