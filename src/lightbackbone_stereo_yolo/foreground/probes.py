"""Controlled preparation and comparisons shared by C0/COST0 acquisition."""
from __future__ import annotations

from time import perf_counter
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


def restore_frontend_boxes(boxes, geometry: ImageGeometry):
    restored = boxes.clone()
    restored[:, :2] = geometry.to_original(restored[:, :2])
    restored[:, 2:] = geometry.to_original(restored[:, 2:])
    height, width = geometry.original_hw
    restored[:, (0, 2)] = restored[:, (0, 2)].clamp(0, width)
    restored[:, (1, 3)] = restored[:, (1, 3)].clamp(0, height)
    return restored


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


class ModuleIntervals:
    """Scoped module-call intervals; CUDA stream spans include waits, not just kernel work."""

    def __init__(self, modules: dict, device):
        self.modules, self.device = modules, device
        self.handles, self.rows = [], {name: [] for name in modules}

    def __enter__(self):
        for name, module in self.modules.items():
            stack = []

            def before(_module, _args, name=name, stack=stack):
                events = None
                if self.device.type == "cuda":
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    events[0].record(torch.cuda.current_stream(self.device))
                stack.append((perf_counter(), events))

            def after(_module, _args, _result, name=name, stack=stack):
                start, events = stack.pop()
                if events is not None:
                    events[1].record(torch.cuda.current_stream(self.device))
                self.rows[name].append(((perf_counter() - start) * 1000, events))

            self.handles.extend((module.register_forward_pre_hook(before),
                                 module.register_forward_hook(after, always_call=True)))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def summary(self):
        result = {}
        for name, values in self.rows.items():
            spans = []
            for wall, events in values:
                if events is not None:
                    events[1].synchronize()
                    spans.append(events[0].elapsed_time(events[1]))
            result[name] = dict(calls=len(values), host_wall_ms=sum(v[0] for v in values),
                                cuda_stream_ms=sum(spans) if self.device.type == "cuda" else None)
        return result
