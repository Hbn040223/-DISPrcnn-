"""Coordinate-only adaptation; no detector, distance gate or local network is run here."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .contracts import ImageGeometry, RoiGeometry


def make_local_crop(boxes: Tensor, shifts: Tensor, image_hw: tuple[int, int], *, margin=16., grid_size=56):
    """Retain coarse right shifts without falsely clamping both crop origins together."""
    from ..roi import CropMetadata
    if boxes.ndim != 2 or boxes.shape[1] != 4 or shifts.shape != (len(boxes),):
        raise ValueError("left boxes and coarse shifts must align")
    if not torch.isfinite(boxes).all() or not torch.isfinite(shifts).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("finite positive left boxes and finite shifts required")
    if min(image_hw) <= 0 or margin < 0 or grid_size < 1:
        raise ValueError("invalid local crop configuration")
    height, width = image_hw
    crop_width = (boxes[:, 2] - boxes[:, 0] + 2 * margin).clamp_max(width)
    crop_height = (boxes[:, 3] - boxes[:, 1] + 2 * margin).clamp_max(height)
    left = torch.minimum((boxes[:, 0] - margin).clamp_min(0), width - crop_width)
    top = torch.minimum((boxes[:, 1] - margin).clamp_min(0), height - crop_height)
    size = torch.full_like(shifts, grid_size, dtype=torch.long)
    return CropMetadata(left, left - shifts, crop_width, top, crop_height, size, size,
                        stride=4, fixed_size=grid_size)


def crop_geometry(crop) -> RoiGeometry:
    if crop.fixed_size is None:
        raise ValueError("foreground v2 first probe requires a fixed local grid")
    return RoiGeometry(torch.stack((crop.c_l, crop.c_r, crop.y0, crop.c, crop.h_crop), 1),
                       (crop.fixed_size, crop.fixed_size))


def local_matching_validity(disparity_raw: Tensor, has_match: Tensor, foreground: Tensor,
                             geometry: RoiGeometry, image_hw: tuple[int, int], calibration) -> Tensor:
    if disparity_raw.shape != has_match.shape or foreground.shape != has_match.shape:
        raise ValueError("matching and foreground masks must align with disparity")
    if has_match.dtype != torch.bool or foreground.dtype != torch.bool:
        raise ValueError("boolean matching and foreground validity required")
    left, _ = grid_centres(geometry)
    left = left.to(disparity_raw)
    height, width = image_hw
    right_x = left[..., 0] - disparity_raw
    physical = ((left[..., 0] >= 0) & (left[..., 0] < width) & (left[..., 1] >= 0)
                & (left[..., 1] < height) & (right_x >= 0) & (right_x < width))
    return (foreground & has_match & physical & torch.isfinite(disparity_raw)
            & (disparity_raw - calibration.delta_cx_px > 0))


def gt_search_support(disparity_raw_gt: Tensor, geometry: RoiGeometry, dmax_roi: int) -> Tensor:
    windows = geometry.windows.to(disparity_raw_gt)
    offset = (windows[:, 0] - windows[:, 1])[:, None, None]
    scale = (windows[:, 3] / geometry.grid_hw[1])[:, None, None]
    residual = (disparity_raw_gt - offset) / scale
    return torch.isfinite(residual) & (residual.abs() <= dmax_roi)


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
