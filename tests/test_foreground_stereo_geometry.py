"""Analytic coordinates expose duplicate delta_cx and half-pixel/ROI-unit errors."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_roi_disparity_restoration_uses_each_real_width_and_clamped_origins():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    from lightbackbone_stereo_yolo.foreground.local_adapter import restore_raw_disparity, grid_centres
    # Common 4-column output: first ROI uses 2 original px/bin, second uses 4.
    roi = RoiGeometry(torch.tensor([[0., 0., 0., 8., 4.], [12., 8., 2., 16., 4.]]), (2, 4))
    actual = restore_raw_disparity(torch.ones(2, 2, 4), roi)
    torch.testing.assert_close(actual[0], torch.full((2, 4), 2.))
    torch.testing.assert_close(actual[1], torch.full((2, 4), 8.))
    left, right = grid_centres(roi)
    torch.testing.assert_close(left[0, 0, :, 0], torch.tensor([1., 3., 5., 7.]))
    torch.testing.assert_close(left[1, 0, :, 0], torch.tensor([14., 18., 22., 26.]))
    torch.testing.assert_close(right[1, 0, :, 0], torch.tensor([10., 14., 18., 22.]))


def test_calibration_uses_raw_disparity_and_subtracts_delta_cx_once():
    from lightbackbone_stereo_yolo.foreground.contracts import RectifiedCalibration
    calibration = RectifiedCalibration(fB_px_m=100., delta_cx_px=2.)
    depth, valid = calibration.depth_from_raw(torch.tensor([22., 12., 7., 2., 1., float("nan")]))
    torch.testing.assert_close(depth[:3], torch.tensor([5., 10., 20.]))
    assert valid.tolist() == [True, True, True, False, False, False]
    assert torch.isnan(depth[3:]).all()
    assert calibration.d10_raw_px == 12.


def test_letterbox_and_padding_invert_without_extra_half_pixel():
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry
    native = ImageGeometry((375, 1242), (384, 1248), (1., 1.), (3., 4.))
    points = torch.tensor([[.5, .5], [1241.5, 374.5]])
    torch.testing.assert_close(native.to_input(points), torch.tensor([[3.5, 4.5], [1244.5, 378.5]]))
    torch.testing.assert_close(native.to_original(native.to_input(points)), points, atol=1e-4, rtol=0)
    scaled = ImageGeometry((4, 8), (6, 6), (.5, .5), (1., 2.))
    torch.testing.assert_close(scaled.to_original(torch.tensor([[1.25, 2.25], [4.75, 3.75]])),
                               torch.tensor([[.5, .5], [7.5, 3.5]]))


def test_compact_binary_mask_maps_to_roi_without_inventing_probability():
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry, RoiGeometry
    from lightbackbone_stereo_yolo.foreground.local_adapter import sample_compact_masks
    # Original 4x4 foreground has its right half set; mask stores 1x2 cells.
    mask = torch.tensor([[[False, True]]])
    geometry = ImageGeometry((4, 4), (1, 2), (.5, .25), (0., 0.))
    roi = RoiGeometry(torch.tensor([[0., 0., 0., 4., 4.]]), (2, 4))
    sampled, observed = sample_compact_masks(mask, geometry, roi, mask_kind="binary")
    assert sampled.dtype == torch.bool
    assert sampled.tolist() == [[[False, False, True, True], [False, False, True, True]]]
    assert observed.all()


def test_outside_image_and_mask_padding_never_count_as_observed_foreground():
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry, RoiGeometry
    from lightbackbone_stereo_yolo.foreground.local_adapter import sample_compact_masks
    # Two horizontal sample centres outside the original [0,4) field of view.
    roi = RoiGeometry(torch.tensor([[-2., -2., 0., 8., 4.]]), (2, 4))
    geometry = ImageGeometry((4, 4), (6, 6), (1., 1.), (1., 1.))
    sampled, observed = sample_compact_masks(torch.ones(1, 6, 6, dtype=torch.bool), geometry, roi,
                                            mask_kind="binary")
    assert observed[0, 0].tolist() == [False, True, True, False]
    assert sampled[0, 0].tolist() == [False, True, True, False]


@pytest.mark.parametrize("args", [((4, 4), (4, 4), (1., 1.), (0., 0.), 1),
    ((4, 4), (2, 4), (1., 1.), (0., 0.), 0),
    ((4, 4), (4, 4), (0., 1.), (0., 0.), 0)])
def test_cropping_or_invalid_image_mapping_is_rejected(args):
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry
    with pytest.raises(ValueError):
        ImageGeometry(*args)


def test_synthetic_translation_has_original_pixel_error_below_one_e_minus_four():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    from lightbackbone_stereo_yolo.foreground.local_adapter import restore_raw_disparity
    # 112 original pixels across 56 bins => 2 px/bin; crop starts differ by 20 px.
    roi = RoiGeometry(torch.tensor([[40., 20., 0., 112., 56.]]), (56, 56))
    disparity = restore_raw_disparity(torch.full((1, 56, 56), 2.125), roi)
    assert (disparity - 24.25).abs().max().item() <= 1e-4


def test_validated_roi_selection_keeps_geometry_without_revalidation_side_effects():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    geometry = RoiGeometry(torch.tensor([[0., -6., 0., 8., 4.], [20., 10., 0., 8., 4.]]), (56, 56))
    selected = geometry.select(1)
    assert selected.windows.tolist() == [[20., 10., 0., 8., 4.]]
    assert selected.grid_hw == (56, 56)
    with pytest.raises(IndexError):
        geometry.select(2)
