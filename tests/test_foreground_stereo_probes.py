"""Controlled COST0 input geometry and A/A comparison, independent of GPU timing."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_native_frontend_input_only_pads_and_retains_all_original_rgb_values():
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor
    image = np.zeros((3, 5, 3), dtype=np.uint8)
    image[0, 0] = [255, 0, 0]
    image[-1, -1] = [0, 255, 0]
    tensor, geometry = prepare_official_tensor(image, "native")
    assert tensor.shape == (1, 3, 32, 32)
    assert geometry.scale_xy == (1., 1.)
    assert geometry.pad_left_top == (0., 0.)
    torch.testing.assert_close(tensor[0, :, :3, :5], torch.from_numpy(image.copy()).permute(2, 0, 1) / 255.)
    assert tensor[0, :, 3:, :].unique().item() == torch.tensor(114. / 255.).item()


def test_long640_uses_actual_rectangular_tensor_and_invertible_rounding_scales():
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor
    tensor, geometry = prepare_official_tensor(np.zeros((375, 1242, 3), dtype=np.uint8), "long640")
    assert tensor.shape == (1, 3, 224, 640)
    assert geometry.scale_xy == (640. / 1242., 193. / 375.)
    torch.testing.assert_close(geometry.to_original(torch.tensor([[640., 193.]])),
                               torch.tensor([[1242., 375.]]), atol=1e-4, rtol=0)


def test_aa_comparison_detects_lost_instance_and_disparity_changes_with_nan_ignored_only_when_equal():
    from lightbackbone_stereo_yolo.foreground.probes import compare_snapshots
    original = dict(ids=np.array([1, 2]), disparity=np.array([1., float("nan")]))
    assert compare_snapshots(original, original)["exact"] is True
    changed = dict(ids=np.array([1]), disparity=np.array([2., float("nan")]))
    report = compare_snapshots(original, changed)
    assert report["exact"] is False
    assert report["fields"]["ids"]["shape_equal"] is False
    assert report["fields"]["disparity"]["max_abs_difference"] == 1.


def test_module_intervals_count_real_calls_and_remove_hooks_on_exit():
    from lightbackbone_stereo_yolo.foreground.probes import ModuleIntervals
    layer = torch.nn.ReLU()
    with ModuleIntervals({"mask": layer}, torch.device("cpu")) as intervals:
        layer(torch.tensor([-1., 2.]))
        layer(torch.tensor([3.]))
    summary = intervals.summary()
    assert summary["mask"]["calls"] == 2
    assert summary["mask"]["host_wall_ms"] >= 0
    assert summary["mask"]["cuda_stream_ms"] is None
    layer(torch.tensor([4.]))
    assert intervals.summary()["mask"]["calls"] == 2


def test_padded_frontend_boxes_are_clipped_in_original_coordinates():
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry
    from lightbackbone_stereo_yolo.foreground.probes import restore_frontend_boxes
    geometry = ImageGeometry((4, 8), (8, 12), (1., 1.), (1., 2.))
    boxes = torch.tensor([[-3., 0., 20., 10.]])
    torch.testing.assert_close(restore_frontend_boxes(boxes, geometry), torch.tensor([[0., 0., 8., 4.]]))
    torch.testing.assert_close(boxes, torch.tensor([[-3., 0., 20., 10.]]))
