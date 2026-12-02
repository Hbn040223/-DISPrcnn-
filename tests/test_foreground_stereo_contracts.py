"""Catch partial frames counted as complete and invalid pixels exposed as free space."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def result(**changes):
    from lightbackbone_stereo_yolo.foreground.contracts import FrameForegroundDisparity, RoiGeometry
    values = dict(frame_id="frame", known_instance_ids=tuple(range(10)),
        processed_instance_ids=(0, 1, 2), pending_instance_ids=tuple(range(3, 10)),
        failed_instance_ids=(2,), instance_ids=(0, 1), source_classes=(2, 0),
        target_groups=("vehicle", "person"), disparity_raw_px=torch.ones(2, 2, 3),
        foreground_valid=torch.ones(2, 2, 3, dtype=torch.bool),
        roi_geometry=RoiGeometry(torch.tensor([[0., 0., 0., 6., 4.]] * 2), (2, 3)),
        admission_reason={i: "UNCERTAIN" for i in range(10)},
        instance_status={0: "delivered", 1: "delivered", 2: "localization_failed",
                         **{i: "pending" for i in range(3, 10)}},
        failure_reasons={2: "no reliable right correspondence"},
        arrival_time_s=10., finished_time_s=10.05, budget_s=.1,
        protocol_id="mechanism-v1", weights_hashes={"reference": "a" * 64})
    values.update(changes)
    return FrameForegroundDisparity(**values)


def test_three_terminal_of_ten_is_partial_with_seven_pending():
    output = result()
    assert output.frame_status == "partial"
    assert output.deadline_status == "within_budget"
    assert output.counts_as_completed_frame is False
    assert output.pending_instance_ids == (3, 4, 5, 6, 7, 8, 9)
    assert output.free_space_inference is False


def test_all_terminal_can_be_complete_over_budget_with_failed_instance():
    output = result(known_instance_ids=(0, 1, 2), pending_instance_ids=(),
        admission_reason={i: "UNCERTAIN" for i in range(3)},
        instance_status={0: "delivered", 1: "delivered", 2: "localization_failed"},
        finished_time_s=10.2)
    assert output.frame_status == "complete"
    assert output.deadline_status == "over_budget"
    assert output.counts_as_completed_frame is True
    assert output.failed_instance_ids == (2,)


def test_input_failure_does_not_become_complete_empty_frame():
    output = result(frame_failure_reason="candidate generation failed")
    assert output.frame_status == "failed"
    assert output.counts_as_completed_frame is False


@pytest.mark.parametrize("change", [
    dict(pending_instance_ids=(2, 3, 4, 5, 6, 7, 8, 9)),
    dict(pending_instance_ids=(3, 4, 5, 6, 7, 8)),
    dict(failed_instance_ids=(7,)), dict(instance_ids=(0, 2)),
    dict(failure_reasons={}), dict(source_classes=(2,)),
    dict(target_groups=("vehicle", "unknown")), dict(free_space_inference=True),
    dict(contracts_version="legacy"), dict(finished_time_s=9.),
])
def test_inconsistent_frame_ledger_is_rejected(change):
    with pytest.raises(ValueError):
        result(**change)


def test_nan_can_exist_only_outside_valid_foreground():
    disparity = torch.ones(2, 2, 3)
    disparity[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        result(disparity_raw_px=disparity)
    valid = torch.ones_like(disparity, dtype=torch.bool)
    valid[0, 0, 0] = False
    assert not result(disparity_raw_px=disparity, foreground_valid=valid).foreground_valid[0, 0, 0]


def test_crossing_target_keeps_valid_far_side_pixels():
    # With fB=100, disparities 20 and 5 correspond to 5 m and 20 m.
    disparity = torch.tensor([[[20., 5., 5.], [20., 5., 5.]]] * 2)
    output = result(disparity_raw_px=disparity)
    assert output.foreground_valid.sum().item() == 12
    assert output.disparity_raw_px[0, 0, 1].item() == 5.


def test_empty_detection_result_is_observed_scope_with_no_free_space_claim():
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    output = result(known_instance_ids=(), processed_instance_ids=(), pending_instance_ids=(),
        failed_instance_ids=(), instance_ids=(), source_classes=(), target_groups=(),
        disparity_raw_px=torch.empty(0, 2, 3), foreground_valid=torch.empty(0, 2, 3, dtype=torch.bool),
        roi_geometry=RoiGeometry(torch.empty(0, 5), (2, 3)), admission_reason={}, instance_status={},
        failure_reasons={})
    assert output.frame_status == "complete"
    assert output.free_space_inference is False


def test_stereo_frame_rejects_image_dimensions_different_from_original_geometry():
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry, RectifiedCalibration, StereoFrame
    with pytest.raises(ValueError):
        StereoFrame("frame", torch.zeros(3, 4, 8), torch.zeros(3, 4, 8),
                    RectifiedCalibration(100., 2.), 10.,
                    ImageGeometry((4, 10), (4, 10), (1., 1.), (0., 0.)))


def test_uncertain_candidate_cannot_be_recorded_as_successful_far_skip():
    with pytest.raises(ValueError):
        result(failed_instance_ids=(), failure_reasons={},
               instance_status={0: "delivered", 1: "delivered", 2: "skipped_far",
                                **{i: "pending" for i in range(3, 10)}})
