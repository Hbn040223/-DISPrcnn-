"""No uncalibrated, unsupported or boundary object may be rejected as FAR."""
from pathlib import Path
import sys
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def evidence(**changes):
    from lightbackbone_stereo_yolo.foreground.admission import CoarseEvidence
    values = dict(instance_id=7, candidate_offsets_raw_px=(20.,), point_support=64,
        search_coverage_status="sufficient", match_quality_features={}, nearest_z_lower_m=None,
        nearest_z_upper_m=None, calibrated=False, right_window_proposals=(20.,), failure_reason=None)
    values.update(changes)
    return CoarseEvidence(**values)


@pytest.mark.parametrize("bounds,reason", [((1., 1.5), "NEAR"), ((9., 11.), "BOUNDARY"),
    ((10., 12.), "BOUNDARY"), ((8., 9.), "NEAR")])
def test_near_crossing_and_touching_instances_are_computed(bounds, reason):
    from lightbackbone_stereo_yolo.foreground.admission import decide_admission, AdmissionPolicy
    result = decide_admission(evidence(nearest_z_lower_m=bounds[0], nearest_z_upper_m=bounds[1], calibrated=True),
                              AdmissionPolicy(allow_far_rejection=True, nearest_surface_calibration_verified=True))
    assert result.compute is True
    assert result.reason == reason


@pytest.mark.parametrize("change", [dict(calibrated=False), dict(search_coverage_status="endpoint"),
    dict(point_support=0, failure_reason="no_support", right_window_proposals=()),
    dict(search_coverage_status="insufficient"), dict(failure_reason="weak_texture")])
def test_unreliable_far_bounds_cannot_skip_local_computation(change):
    from lightbackbone_stereo_yolo.foreground.admission import decide_admission, AdmissionPolicy
    values = dict(nearest_z_lower_m=20., nearest_z_upper_m=30., calibrated=True)
    values.update(change)
    result = decide_admission(evidence(**values), AdmissionPolicy(allow_far_rejection=True, nearest_surface_calibration_verified=True))
    assert result.compute is True
    assert result.reason == "UNCERTAIN"


def test_far_rejection_requires_separate_nearest_surface_calibration_and_defaults_off():
    from lightbackbone_stereo_yolo.foreground.admission import decide_admission, AdmissionPolicy
    row = evidence(nearest_z_lower_m=11., nearest_z_upper_m=15., calibrated=True)
    assert decide_admission(row).compute is True
    assert decide_admission(row, AdmissionPolicy(allow_far_rejection=True)).compute is True
    result = decide_admission(row, AdmissionPolicy(allow_far_rejection=True, nearest_surface_calibration_verified=True))
    assert result.compute is False
    assert result.reason == "FAR_CONFIRMED"


def test_batched_coarse_search_recovers_observable_disparity_below_two_metres():
    from lightbackbone_stereo_yolo.foreground.coarse_match import build_coarse_evidence
    from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry, RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.admission import decide_admission
    generator = torch.Generator().manual_seed(3)
    left = torch.randn(1, 24, 8, 32, generator=generator)
    right = torch.zeros_like(left)
    right[..., :18] = left[..., 14:]
    # 56 px with fB=80 => 1.43m; the former 2m lower search limit would exclude it.
    masks = torch.zeros(1, 8, 32, dtype=torch.bool)
    masks[:, :, 16:28] = True
    rows = build_coarse_evidence(left, right, masks, (32, 128), RectifiedCalibration(80.), instance_ids=(7,))
    assert rows[0].candidate_offsets_raw_px[0] == 56.
    assert rows[0].point_support > 8
    assert rows[0].calibrated is False
    assert decide_admission(rows[0]).compute is True


def test_no_foreground_support_is_explicit_and_never_fabricates_a_right_window():
    from lightbackbone_stereo_yolo.foreground.coarse_match import build_coarse_evidence
    from lightbackbone_stereo_yolo.foreground.contracts import RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.admission import decide_admission
    features = torch.ones(1, 8, 4, 8)
    rows = build_coarse_evidence(features, features, torch.zeros(1, 4, 8, dtype=torch.bool),
        (16, 32), RectifiedCalibration(80.), instance_ids=(4,))
    assert rows[0].failure_reason == "insufficient_foreground_support"
    assert rows[0].right_window_proposals == ()
    assert decide_admission(rows[0]).compute is True
    assert decide_admission(rows[0]).localization_ready is False
