"""Real encoder/aggregation modules exercise Route A ledger and correspondence validity."""
from pathlib import Path
import sys
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def fixture(empty_mask=False):
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame, ImageGeometry, RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.official_frontend import InstanceCandidates, CompactMask
    from lightbackbone_stereo_yolo.lightstereo_encoder import LightStereoFeatureEncoder
    from lightbackbone_stereo_yolo.local_disparity import RegularizedIDispHead

    class PoolBackbone(nn.Module):
        output_channels = (3, 3, 3, 3)
        def forward(self, images):
            return [F.avg_pool2d(images, stride) for stride in (4, 8, 16, 32)]

    encoder = LightStereoFeatureEncoder(PoolBackbone(), 3)
    with torch.no_grad():
        for adapter in encoder.adapters:
            adapter.weight.zero_()
            adapter.bias.zero_()
            for channel in range(3):
                adapter.weight[channel, channel] = 1.
    head = RegularizedIDispHead(3, 16, hidden_channels=4, cost_backend="bmm")
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
    geometry = ImageGeometry((32, 128), (32, 128), (1., 1.), (0., 0.))
    left = torch.randint(0, 256, (3, 32, 128), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    right = torch.zeros_like(left)
    right[:, :, :72] = left[:, :, 56:]
    frame = StereoFrame("fixture", left, right, RectifiedCalibration(80.), perf_counter(), geometry)
    mask = CompactMask(torch.empty(0, 0, dtype=torch.bool), (0, 0, 0, 0), geometry) if empty_mask else CompactMask(
        torch.ones(32, 48, dtype=torch.bool), (64, 0, 112, 32), geometry)
    candidates = InstanceCandidates("fixture", "a" * 64, torch.tensor([7]), torch.tensor([[64., 0., 112., 32.]]),
        torch.tensor([.9]), torch.tensor([2]), ("vehicle",), (mask,), {})
    return encoder, head, frame, candidates


def test_local_pipeline_runs_real_local_head_and_reports_processed_candidate():
    from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline as RouteA
    from lightbackbone_stereo_yolo.foreground.local_adapter import grid_centres
    encoder, head, frame, candidates = fixture()
    route = RouteA(encoder, head, dict(mean=(.5,) * 3, std=(1.,) * 3), {"stereo_reference": "b" * 64}, torch.device("cpu"))
    result = route.run(frame, candidates=candidates)
    assert result.frame_status == "complete"
    assert result.processed_instance_ids == (7,)
    assert result.instance_ids == (7,)
    assert result.foreground_valid.any()
    left, _ = grid_centres(result.roi_geometry)
    right_x = left[..., 0] - result.disparity_raw_px
    assert (right_x[result.foreground_valid] >= 0).all()
    assert route.last_trace["far_rejection_enabled"] is False
    assert route.last_trace["candidates"]["boxes_original"] == [[64., 0., 112., 32.]]


def test_missing_foreground_is_failed_instance_not_far_or_missing_candidate():
    from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline as RouteA
    encoder, head, frame, candidates = fixture(empty_mask=True)
    route = RouteA(encoder, head, dict(mean=(.5,) * 3, std=(1.,) * 3), {"stereo_reference": "b" * 64}, torch.device("cpu"))
    result = route.run(frame, candidates=candidates)
    assert result.frame_status == "complete"
    assert result.failed_instance_ids == (7,)
    assert result.instance_ids == ()
    assert result.admission_reason[7] == "UNCERTAIN"
    assert result.instance_status[7] == "localization_failed"


def test_runtime_error_retains_known_pending_ids_and_failed_frame():
    from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline as RouteA
    _, head, frame, candidates = fixture()
    route = RouteA(nn.Identity(), head, dict(mean=(.5,) * 3, std=(1.,) * 3), {"stereo_reference": "b" * 64}, torch.device("cpu"))
    result = route.run(frame, candidates=candidates)
    assert result.frame_status == "failed"
    assert result.pending_instance_ids == (7,)
    assert result.instance_ids == ()
    assert "TypeError" in result.frame_failure_reason


def test_frontend_exception_is_failed_frame_instead_of_empty_obstacle_result():
    from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline as RouteA
    encoder, head, frame, _ = fixture()
    def failed_frontend(_frame):
        raise RuntimeError("frontend inference failure")
    route = RouteA(encoder, head, dict(mean=(.5,) * 3, std=(1.,) * 3),
                   {"stereo_reference": "b" * 64}, torch.device("cpu"), failed_frontend)
    result = route.run(frame)
    assert result.frame_status == "failed"
    assert result.free_space_inference is False
    assert "frontend inference failure" in result.frame_failure_reason
