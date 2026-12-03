"""Lossless binary-mask and identity adaptation of the pinned official frontend."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor
from torch.nn import functional as F

from .contracts import ImageGeometry, RoiGeometry
from .local_adapter import grid_centres
from .probes import restore_frontend_boxes


COCO_GROUPS = {0: "person", 1: "two_wheeler", 2: "vehicle", 3: "two_wheeler", 5: "vehicle", 7: "vehicle"}
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class CompactMask:
    values: Tensor
    extent_input_xyxy: tuple[int, int, int, int]
    image_geometry: ImageGeometry
    mask_kind: str = "binary"

    def __post_init__(self):
        x0, y0, x1, y1 = self.extent_input_xyxy
        height, width = self.image_geometry.input_hw
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError("compact mask extent outside model image")
        if self.values.shape != (y1 - y0, x1 - x0) or self.values.dtype != torch.bool:
            raise ValueError("compact binary mask shape/dtype mismatch")
        if self.mask_kind != "binary":
            raise ValueError("official binary masks are not calibrated probabilities")

    @classmethod
    def from_crop(cls, values, extent, geometry):
        values = torch.as_tensor(values)
        if values.ndim != 2 or ((values != 0) & (values != 1)).any():
            raise ValueError("official binary mask must contain only 0/1")
        values = values.bool()
        x0, y0, x1, y1 = map(int, extent)
        if values.shape != (y1 - y0, x1 - x0):
            raise ValueError("official crop metadata and pixels disagree")
        ys, xs = values.nonzero(as_tuple=True)
        if not len(xs):
            return cls(values.new_empty((0, 0)), (0, 0, 0, 0), geometry)
        lo_x, hi_x = int(xs.min()), int(xs.max()) + 1
        lo_y, hi_y = int(ys.min()), int(ys.max()) + 1
        return cls(values[lo_y:hi_y, lo_x:hi_x].clone(),
                   (x0 + lo_x, y0 + lo_y, x0 + hi_x, y0 + hi_y), geometry)

    def sample(self, roi: RoiGeometry) -> Tensor:
        left, _ = grid_centres(roi)
        left = left.to(device=self.values.device, dtype=torch.float32)
        height, width = self.image_geometry.original_hw
        observed = ((left[..., 0] >= 0) & (left[..., 0] < width)
                    & (left[..., 1] >= 0) & (left[..., 1] < height))
        if not self.values.numel():
            return torch.zeros_like(observed)
        xy = self.image_geometry.to_input(left)
        xy = xy - xy.new_tensor(self.extent_input_xyxy[:2])
        grid = xy / xy.new_tensor(self.values.shape[::-1]) * 2 - 1
        values = self.values[None, None].float().expand(len(roi.windows), -1, -1, -1)
        sampled = F.grid_sample(values, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
        return (sampled > .5) & observed


@dataclass(frozen=True)
class InstanceCandidates:
    frame_id: str
    weights_sha256: str
    model_instance_ids: Tensor
    boxes_original: Tensor
    scores: Tensor
    source_classes: Tensor
    target_groups: tuple[str, ...]
    masks: tuple[CompactMask | None, ...]
    stage_counts: dict

    def __post_init__(self):
        count = len(self.model_instance_ids)
        if self.boxes_original.shape != (count, 4) or self.scores.shape != (count,) or self.source_classes.shape != (count,):
            raise ValueError("candidate fields do not align")
        if len(self.target_groups) != count or len(self.masks) != count:
            raise ValueError("candidate masks/classes do not align")
        if len(set(self.model_instance_ids.tolist())) != count:
            raise ValueError("duplicate model instance identity")
        if not self.frame_id or len(self.weights_sha256) != 64:
            raise ValueError("candidate provenance is required")


def _assemble(frame_id, weights_sha256, boxes, scores, classes, masks, capacity_status):
    selected = [index for index, value in enumerate(classes.tolist()) if int(value) in COCO_GROUPS]
    ids = torch.tensor(selected, device=classes.device, dtype=torch.long)
    return InstanceCandidates(frame_id, weights_sha256, ids, boxes[ids], scores[ids], classes[ids].long(),
        tuple(COCO_GROUPS[int(classes[i])] for i in selected), tuple(masks[i] for i in selected),
        dict(official_results=len(classes), target_results=len(selected),
             capacity_truncation_status=capacity_status, mask_kind="binary"))


def compact_dense_masks(values: Tensor, geometry: ImageGeometry):
    """One batched extent transfer replaces four GPU scalar synchronizations per mask."""
    if values.ndim != 3 or tuple(values.shape[1:]) != tuple(geometry.input_hw):
        raise ValueError("dense official masks and image geometry disagree")
    if values.dtype not in (torch.uint8, torch.bool):
        raise ValueError("pinned official masks must be binary uint8/bool")
    if values.dtype == torch.uint8 and (values > 1).any():
        raise ValueError("official binary masks contain values outside 0/1")
    binary = values.to(dtype=torch.bool, copy=True)
    if not len(binary):
        return []
    height, width = geometry.input_hw
    occupied_rows, occupied_cols = binary.any(2), binary.any(1)
    xs = torch.arange(width, device=binary.device)[None]
    ys = torch.arange(height, device=binary.device)[None]
    left = torch.where(occupied_cols, xs, width).amin(1)
    right = torch.where(occupied_cols, xs, -1).amax(1) + 1
    top = torch.where(occupied_rows, ys, height).amin(1)
    bottom = torch.where(occupied_rows, ys, -1).amax(1) + 1
    extents = torch.stack((left, top, right, bottom), 1).cpu().tolist()
    result = []
    for index, (x0, y0, x1, y1) in enumerate(extents):
        if x1 <= x0 or y1 <= y0:
            result.append(CompactMask(binary.new_empty((0, 0)), (0, 0, 0, 0), geometry))
        else:
            result.append(CompactMask(binary[index, y0:y1, x0:x1], (x0, y0, x1, y1), geometry))
    return result


def adapt_official_result(result, geometry: ImageGeometry, *, frame_id: str, weights_sha256: str):
    data = result.boxes.data
    for raw in data[:, 5].long().tolist():
        if raw in COCO_NAMES and result.names[raw] != COCO_NAMES[raw]:
            raise ValueError("checkpoint class names disagree with pinned COCO mapping")
    boxes = restore_frontend_boxes(data[:, :4], geometry)
    masks = [None] * len(data)
    if result.masks is not None:
        if tuple(result.masks.shape[1:]) != tuple(geometry.input_hw):
            raise ValueError("official mask grid differs from frozen model geometry")
        masks = ([CompactMask.from_crop(mask, extent, geometry) for extent, mask in result.masks.crops()]
                 if hasattr(result.masks, "local") else compact_dense_masks(result.masks.data, geometry))
        if len(masks) != len(data):
            raise ValueError("official boxes and masks have different identities")
    return _assemble(frame_id, weights_sha256, boxes, data[:, 4], data[:, 5].long(), masks,
                     "unverified_before_class_and_empty_mask_filter")


def candidates_from_artifact(row: dict, arrays: dict) -> InstanceCandidates:
    """Use the exact COST0 outputs for RA0; no repeated image inference or threshold sweep."""
    if row.get("actual_head") != "one_to_one" or row.get("task_incomplete"):
        raise ValueError("RA0 requires complete one-to-one segmentation outputs")
    if row.get("mask_kind") not in ("binary", None):
        raise ValueError("unsupported official mask semantics")
    g = row["geometry"]
    geometry = ImageGeometry(tuple(g["original_hw"]), tuple(g["input_hw"]),
                             tuple(g["scale_xy"]), tuple(g["pad_left_top"]), g["top_crop_px"])
    data = torch.as_tensor(arrays["boxes_model"]).float()
    boxes = restore_frontend_boxes(data[:, :4], geometry)
    masks = [None] * len(data)
    if "mask_crops_xyxy" in arrays:
        masks = [CompactMask.from_crop(arrays["mask_" + str(i)], extent, geometry)
                 for i, extent in enumerate(arrays["mask_crops_xyxy"])]
        if len(masks) != len(data):
            raise ValueError("corrupt COST0 mask archive")
    candidates = _assemble(row["frame_id"], row["weights_sha256"], boxes, data[:, 4], data[:, 5].long(), masks,
                           row.get("capacity_truncation_status", "unknown"))
    saved = torch.as_tensor(arrays["boxes_original"]).float()
    candidates.stage_counts["stored_box_clipping_corrected"] = bool(not torch.equal(boxes, saved))
    return candidates
