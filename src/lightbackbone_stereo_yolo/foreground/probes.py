"""Controlled preparation and comparisons shared by C0/COST0 acquisition."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .contracts import ImageGeometry


def prepare_official_tensor(rgb: np.ndarray, input_mode: str):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("frontend expects decoded HWC uint8 RGB")
    if input_mode not in ("native", "long640"):
        raise ValueError("only the two preregistered frontend input geometries are supported")
    height, width = rgb.shape[:2]
    if min(height, width) < 1:
        raise ValueError("empty input image")
    tensor = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)[None].float() / 255.
    resized_h, resized_w = height, width
    if input_mode == "long640":
        ratio = 640. / max(height, width)
        resized_h, resized_w = max(1, round(height * ratio)), max(1, round(width * ratio))
        tensor = F.interpolate(tensor, size=(resized_h, resized_w), mode="bilinear", align_corners=False)
    pad_h, pad_w = (-resized_h) % 32, (-resized_w) % 32
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), value=114. / 255.)
    geometry = ImageGeometry((height, width), (resized_h + pad_h, resized_w + pad_w),
                             (resized_w / width, resized_h / height), (0., 0.))
    return tensor, geometry


def compare_snapshots(reference: dict, candidate: dict) -> dict:
    fields = {}
    for key in reference.keys() | candidate.keys():
        left, right = reference.get(key), candidate.get(key)
        equal_shape = left is not None and right is not None and left.shape == right.shape
        exact = equal_shape and np.array_equal(left, right, equal_nan=True)
        finite = np.isfinite(left) & np.isfinite(right) if equal_shape else None
        maximum = (float(np.abs(left[finite].astype(np.float64) - right[finite].astype(np.float64)).max())
                   if equal_shape and finite.any() else None)
        fields[key] = dict(shape_equal=bool(equal_shape), exact=bool(exact), max_abs_difference=maximum)
    return dict(exact=all(row["exact"] for row in fields.values()), fields=fields)
