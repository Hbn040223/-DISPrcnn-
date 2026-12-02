"""Coordinate-only adaptation; no detector, distance gate or local network is run here."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .contracts import ImageGeometry, RoiGeometry


def restore_raw_disparity(disparity_roi: Tensor, roi: RoiGeometry) -> Tensor:
    if disparity_roi.shape != (len(roi.windows), *roi.grid_hw):
        raise ValueError("local disparity must align with ROI geometry")
    windows = roi.windows.to(disparity_roi)
    return (disparity_roi * (windows[:, 3] / roi.grid_hw[1])[:, None, None]
            + (windows[:, 0] - windows[:, 1])[:, None, None])


def grid_centres(roi: RoiGeometry) -> tuple[Tensor, Tensor]:
    windows = roi.windows
    height, width = roi.grid_hw
    rows = (torch.arange(height, device=windows.device, dtype=windows.dtype) + .5) / height
    cols = (torch.arange(width, device=windows.device, dtype=windows.dtype) + .5) / width
    y = windows[:, 2, None, None] + windows[:, 4, None, None] * rows[None, :, None]
    offset_x = windows[:, 3, None, None] * cols[None, None, :]
    left_x = windows[:, 0, None, None] + offset_x
    right_x = windows[:, 1, None, None] + offset_x
    y, left_x, right_x = torch.broadcast_tensors(y, left_x, right_x)
    return torch.stack((left_x, y), -1), torch.stack((right_x, y), -1)


def sample_compact_masks(masks: Tensor, geometry: ImageGeometry, roi: RoiGeometry, *,
                         mask_kind: str) -> tuple[Tensor, Tensor]:
    """Sample compact masks without materialising N original-resolution images.

    Binary masks use nearest-neighbour sampling and stay boolean. Soft masks
    use bilinear sampling; returned observed coverage is independent of value.
    """
    if mask_kind not in ("binary", "probability"):
        raise ValueError("mask kind must explicitly identify binary or probability values")
    if masks.shape != (len(roi.windows), *geometry.input_hw):
        raise ValueError("compact mask geometry/instance count mismatch")
    if mask_kind == "binary" and masks.dtype != torch.bool:
        raise ValueError("binary mask must use boolean dtype")
    if mask_kind == "probability" and (not masks.is_floating_point() or not torch.isfinite(masks).all()
                                      or (masks < 0).any() or (masks > 1).any()):
        raise ValueError("soft mask must contain finite values in [0,1]")
    left, _ = grid_centres(roi)
    left = left.to(device=masks.device, dtype=torch.float32)
    original_height, original_width = geometry.original_hw
    observed = ((left[..., 0] >= 0) & (left[..., 0] < original_width)
                & (left[..., 1] >= 0) & (left[..., 1] < original_height))
    compact = geometry.to_input(left)
    height, width = geometry.input_hw
    grid = compact / compact.new_tensor((width, height)) * 2 - 1
    if not len(masks):
        return masks.new_empty((0, *roi.grid_hw)), observed
    sampled = F.grid_sample(masks[:, None].float(), grid, mode="nearest" if mask_kind == "binary" else "bilinear",
                            padding_mode="zeros", align_corners=False)[:, 0]
    if mask_kind == "binary":
        return (sampled > .5) & observed, observed
    return sampled.masked_fill(~observed, 0), observed
