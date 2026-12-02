"""Foreground-disparity v2: original-pixel units, explicit failures and full field of view."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


CONTRACTS_VERSION = "foreground-disparity-v2"
TARGET_GROUPS = ("vehicle", "person", "two_wheeler")


@dataclass(frozen=True)
class RectifiedCalibration:
    fB_px_m: float
    delta_cx_px: float = 0.

    def __post_init__(self):
        if not isfinite(self.fB_px_m) or self.fB_px_m <= 0 or not isfinite(self.delta_cx_px):
            raise ValueError("finite rectified calibration and positive fB required")

    @property
    def d10_raw_px(self) -> float:
        return self.fB_px_m / 10. + self.delta_cx_px

    def depth_from_raw(self, disparity_raw_px: Tensor) -> tuple[Tensor, Tensor]:
        geom = disparity_raw_px - self.delta_cx_px
        valid = torch.isfinite(geom) & (geom > 0)
        return torch.where(valid, self.fB_px_m / geom, torch.full_like(geom, float("nan"))), valid


@dataclass(frozen=True)
class ImageGeometry:
    """Original continuous pixel coordinates -> compact image/mask coordinates.

    Coordinates denote pixel centres at .5, 1.5, ...; padding and resizing
    therefore need no extra half-pixel correction. input_hw is the actual grid.
    """
    original_hw: tuple[int, int]
    input_hw: tuple[int, int]
    scale_xy: tuple[float, float]
    pad_left_top: tuple[float, float]
    top_crop_px: int = 0

    def __post_init__(self):
        if self.top_crop_px != 0:
            raise ValueError("foreground experiment requires full field of view")
        if min(*self.original_hw, *self.input_hw) <= 0:
            raise ValueError("positive image dimensions required")
        if any(not isfinite(v) or v <= 0 for v in self.scale_xy):
            raise ValueError("positive finite image scales required")
        if any(not isfinite(v) or v < 0 for v in self.pad_left_top):
            raise ValueError("padding must be nonnegative and finite")
        for original, actual, scale, padding in zip(
                self.original_hw[::-1], self.input_hw[::-1], self.scale_xy, self.pad_left_top):
            if original * scale + padding > actual + 1e-4:
                raise ValueError("image mapping would crop the original field of view")

    def to_input(self, xy: Tensor) -> Tensor:
        return xy * xy.new_tensor(self.scale_xy) + xy.new_tensor(self.pad_left_top)

    def to_original(self, xy: Tensor) -> Tensor:
        return (xy - xy.new_tensor(self.pad_left_top)) / xy.new_tensor(self.scale_xy)


@dataclass(frozen=True)
class RoiGeometry:
    """[N,5] original-pixel left origin, right origin, top, common width, height.

    Left and right windows share scale and vertical extent. Their origins are
    retained after clamping/recentring, including out-of-view proposals.
    """
    windows: Tensor
    grid_hw: tuple[int, int]

    def __post_init__(self):
        if self.windows.ndim != 2 or self.windows.shape[1] != 5 or not self.windows.is_floating_point():
            raise ValueError("ROI windows must be floating [N,5]")
        if min(self.grid_hw) <= 0 or not torch.isfinite(self.windows).all():
            raise ValueError("finite ROI windows and positive grid dimensions required")
        if (self.windows[:, 3:] <= 0).any():
            raise ValueError("ROI width and height must be positive")

    def select(self, index: int):
        """A row of an already validated batch inherits its invariants without GPU scalar reads."""
        if not isinstance(index, int) or not 0 <= index < len(self.windows):
            raise IndexError("ROI row outside batch")
        selected = object.__new__(RoiGeometry)
        object.__setattr__(selected, "windows", self.windows[index:index + 1])
        object.__setattr__(selected, "grid_hw", self.grid_hw)
        return selected


@dataclass(frozen=True)
class StereoFrame:
    frame_id: str
    left_rgb: Tensor
    right_rgb: Tensor
    rectified_calibration: RectifiedCalibration
    arrival_time_s: float
    image_geometry: ImageGeometry

    def __post_init__(self):
        shape = self.left_rgb.shape
        if len(shape) != 3 or shape[0] != 3 or shape != self.right_rgb.shape:
            raise ValueError("equal CHW RGB stereo images required")
        if tuple(shape[-2:]) != self.image_geometry.original_hw:
            raise ValueError("frame tensors must retain original image dimensions")
        if not self.frame_id or not isfinite(self.arrival_time_s):
            raise ValueError("frame identity and finite arrival time required")


@dataclass(frozen=True)
class FrameForegroundDisparity:
    frame_id: str
    known_instance_ids: tuple[int, ...]
    processed_instance_ids: tuple[int, ...]
    pending_instance_ids: tuple[int, ...]
    failed_instance_ids: tuple[int, ...]
    instance_ids: tuple[int, ...]
    source_classes: tuple[int, ...]
    target_groups: tuple[str, ...]
    disparity_raw_px: Tensor
    foreground_valid: Tensor
    roi_geometry: RoiGeometry
    admission_reason: dict[int, str]
    instance_status: dict[int, str]
    failure_reasons: dict[int, str]
    arrival_time_s: float
    finished_time_s: float
    budget_s: float
    protocol_id: str
    weights_hashes: dict[str, str]
    confidence: Tensor | None = None
    frame_failure_reason: str | None = None
    contracts_version: str = CONTRACTS_VERSION
    coverage_scope: tuple[str, ...] = TARGET_GROUPS
    free_space_inference: bool = False

    def __post_init__(self):
        if self.contracts_version != CONTRACTS_VERSION or self.free_space_inference is not False:
            raise ValueError("unsupported contract or free-space interpretation")
        if not self.protocol_id or not self.frame_id or not self.weights_hashes:
            raise ValueError("frame, protocol and weights provenance required")
        if any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
               for v in self.weights_hashes.values()):
            raise ValueError("weight hashes must be SHA256 hex strings")
        if any(not isfinite(v) for v in (self.arrival_time_s, self.finished_time_s, self.budget_s)):
            raise ValueError("frame times must be finite")
        if self.budget_s <= 0 or self.finished_time_s < self.arrival_time_s:
            raise ValueError("invalid frame timing")
        names = ("known_instance_ids", "processed_instance_ids", "pending_instance_ids",
                 "failed_instance_ids", "instance_ids")
        for name in names:
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError("duplicate instance identity")
        known, processed, pending, failed, delivered = (set(getattr(self, name)) for name in names)
        if processed & pending or processed | pending != known:
            raise ValueError("processed and pending must partition known candidates")
        if not failed <= processed or not delivered <= processed - failed:
            raise ValueError("failed/delivered identities do not match processing ledger")
        if set(self.instance_status) != known or set(self.admission_reason) != known:
            raise ValueError("every known candidate needs status and admission reason")
        if set(self.failure_reasons) != failed or any(not v for v in self.failure_reasons.values()):
            raise ValueError("every failed instance requires a failure reason")
        if any(self.instance_status[i] != "pending" for i in pending):
            raise ValueError("pending identity marked terminal")
        if any(self.instance_status[i] != "delivered" for i in delivered):
            raise ValueError("delivered identity has incorrect status")
        if any(self.instance_status[i] not in ("localization_failed", "matching_failed", "runtime_failed")
               for i in failed):
            raise ValueError("failed identity must have explicit failure status")
        if any(self.instance_status[i] != "skipped_far" for i in processed - failed - delivered):
            raise ValueError("terminal candidate has neither result, failure nor far skip")
        if any(self.admission_reason[i] != "FAR_CONFIRMED" for i in processed - failed - delivered):
            raise ValueError("only confirmed far instances may terminate without computation")
        count = len(self.instance_ids)
        if len(self.source_classes) != count or len(self.target_groups) != count:
            raise ValueError("delivered metadata must align with output instances")
        if set(self.coverage_scope) != set(TARGET_GROUPS) or any(g not in TARGET_GROUPS for g in self.target_groups):
            raise ValueError("unsupported target group")
        shape = (count, *self.roi_geometry.grid_hw)
        if self.disparity_raw_px.shape != shape or self.foreground_valid.shape != shape:
            raise ValueError("foreground and disparity must align with ROI grids")
        if self.roi_geometry.windows.shape[0] != count or self.foreground_valid.dtype != torch.bool:
            raise ValueError("ROI count and boolean validity required")
        if not self.disparity_raw_px.is_floating_point():
            raise ValueError("disparity must be floating point in original pixels")
        if self.foreground_valid.device != self.disparity_raw_px.device:
            raise ValueError("validity and disparity must use the same device")
        if not torch.isfinite(self.disparity_raw_px[self.foreground_valid]).all():
            raise ValueError("nonfinite disparity cannot be valid foreground")
        if self.confidence is not None and self.confidence.shape != shape:
            raise ValueError("confidence must align with delivered grids")

    @property
    def frame_status(self) -> str:
        return "failed" if self.frame_failure_reason is not None else "partial" if self.pending_instance_ids else "complete"

    @property
    def deadline_status(self) -> str:
        return "over_budget" if self.finished_time_s - self.arrival_time_s > self.budget_s else "within_budget"

    @property
    def counts_as_completed_frame(self) -> bool:
        return self.frame_status == "complete"
