"""Whole-instance admission. FAR rejection is off until nearest-surface risk is calibrated."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CoarseEvidence:
    instance_id: int
    candidate_offsets_raw_px: tuple[float, ...]
    point_support: int
    search_coverage_status: str
    match_quality_features: dict
    nearest_z_lower_m: float | None
    nearest_z_upper_m: float | None
    calibrated: bool
    # Shift proposals become concrete windows using the left crop's real width/origin.
    right_window_proposals: tuple[float, ...]
    failure_reason: str | None


@dataclass(frozen=True)
class AdmissionPolicy:
    allow_far_rejection: bool = False
    nearest_surface_calibration_verified: bool = False
    threshold_m: float = 10.

    def __post_init__(self):
        if self.threshold_m != 10.:
            raise ValueError("this protocol freezes whole-instance admission at 10m")


@dataclass(frozen=True)
class AdmissionDecision:
    instance_id: int
    compute: bool
    reason: str
    localization_ready: bool


def decide_admission(evidence: CoarseEvidence, policy: AdmissionPolicy | None = None) -> AdmissionDecision:
    policy = AdmissionPolicy() if policy is None else policy
    ready = bool(evidence.right_window_proposals)
    lower, upper = evidence.nearest_z_lower_m, evidence.nearest_z_upper_m
    trusted = (evidence.calibrated and policy.nearest_surface_calibration_verified
               and evidence.search_coverage_status == "sufficient" and evidence.point_support > 0
               and evidence.failure_reason is None and lower is not None and upper is not None
               and isfinite(lower) and isfinite(upper) and 0 < lower <= upper)
    if trusted:
        if upper <= policy.threshold_m:
            return AdmissionDecision(evidence.instance_id, True, "NEAR", ready)
        if lower <= policy.threshold_m:
            return AdmissionDecision(evidence.instance_id, True, "BOUNDARY", ready)
        if policy.allow_far_rejection:
            return AdmissionDecision(evidence.instance_id, False, "FAR_CONFIRMED", ready)
    return AdmissionDecision(evidence.instance_id, True, "UNCERTAIN", ready)
