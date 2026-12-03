"""Left-frontend diagnostics; missing GT never disappears from coverage denominators."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F
from ..training_metrics import _pairwise_iou


def unique_group_matches(ious, pred_groups, gt_groups, threshold=.5):
    edges = [(-float(ious[p, g]), p, g) for p in range(len(pred_groups)) for g in range(len(gt_groups))
             if pred_groups[p] == gt_groups[g] and ious[p, g] >= threshold]
    matched, used = {}, set()
    degree = {}
    for _, pred, _ in edges:
        degree[pred] = degree.get(pred, 0) + 1
    for _, pred, gt in sorted(edges):
        if pred not in used and gt not in matched:
            used.add(pred)
            matched[gt] = pred
    return matched, sorted(p for p, n in degree.items() if n > 1)


def frontend_coverage(pred_boxes: Tensor, pred_masks: Tensor, pred_groups: tuple[str, ...],
                      gt_boxes: Tensor, gt_masks: Tensor, gt_groups: tuple[str, ...],
                      gt_near_pixels: Tensor | None = None, *, iou_threshold: float = .5) -> dict:
    if pred_masks.dtype != torch.bool or gt_masks.dtype != torch.bool or gt_masks.ndim != 3:
        raise ValueError("aligned boolean foreground masks required")
    if pred_masks.shape[1:] != gt_masks.shape[1:] or len(pred_masks) != len(pred_boxes) or len(gt_masks) != len(gt_boxes):
        raise ValueError("prediction/GT shapes do not align")
    if len(pred_groups) != len(pred_masks) or len(gt_groups) != len(gt_masks):
        raise ValueError("group metadata does not align")
    near = torch.zeros_like(gt_masks) if gt_near_pixels is None else gt_near_pixels
    if near.dtype != torch.bool or near.shape != gt_masks.shape or (near & ~gt_masks).any():
        raise ValueError("near references must be a subset of credible GT foreground")
    ious = _pairwise_iou(pred_boxes, gt_boxes)
    unique, ambiguous = unique_group_matches(ious, pred_groups, gt_groups, iou_threshold)
    targets, used = [], set()
    for index, group in enumerate(gt_groups):
        same = torch.tensor([value == group for value in pred_groups], dtype=torch.bool, device=pred_boxes.device)
        associated = torch.where(same & (ious[:, index] >= iou_threshold))[0].tolist()
        used.update(associated)
        union = pred_masks[associated].any(0) if associated else torch.zeros_like(gt_masks[index])
        gt_pixels = int(gt_masks[index].sum())
        covered = int((union & gt_masks[index]).sum())
        near_pixels = int(near[index].sum())
        near_covered = int((union & near[index]).sum())
        targets.append(dict(gt_index=index, group=group, discovered=index in unique,
            eligible_candidate=bool(associated), unique_prediction_index=unique.get(index),
            best_group_iou=float(ious[same, index].max()) if same.any() else 0.,
            associated_prediction_ids=associated, associated_prediction_count=len(associated),
            gt_pixels=gt_pixels, covered_pixels=covered, foreground_coverage=covered / gt_pixels if gt_pixels else None,
            observed_near=near_pixels > 0, near_pixels=near_pixels, near_covered_pixels=near_covered,
            near_coverage=near_covered / near_pixels if near_pixels else None))
    gt_total = sum(t["gt_pixels"] for t in targets)
    covered_total = sum(t["covered_pixels"] for t in targets)
    near_total = sum(t["near_pixels"] for t in targets)
    near_covered = sum(t["near_covered_pixels"] for t in targets)
    return dict(gt_instances=len(targets), discovered_instances=sum(t["discovered"] for t in targets),
                eligible_gt_instances=sum(t["eligible_candidate"] for t in targets), ambiguous_prediction_ids=ambiguous,
                gt_foreground_pixels=gt_total, covered_foreground_pixels=covered_total,
                foreground_coverage=covered_total / gt_total if gt_total else None,
                near_gt_pixels=near_total, near_covered_pixels=near_covered,
                near_coverage=near_covered / near_total if near_total else None,
                unmatched_predictions_reference_unknown=sorted(set(range(len(pred_boxes))) - used),
                targets=targets)


def coverage_partition(reference: Tensor, candidate: Tensor, gt: Tensor) -> dict:
    if reference.dtype != torch.bool or candidate.dtype != torch.bool or gt.dtype != torch.bool:
        raise ValueError("coverage partition requires boolean masks")
    if reference.shape != gt.shape or candidate.shape != gt.shape:
        raise ValueError("coverage partition shapes differ")
    return dict(gt_pixels=int(gt.sum()), both=int((reference & candidate & gt).sum()),
                reference_only=int((reference & ~candidate & gt).sum()),
                candidate_only=int((~reference & candidate & gt).sum()),
                neither=int((~reference & ~candidate & gt).sum()))


def project_foreground_grids(disparity: Tensor, valid: Tensor, geometry, image_hw):
    """Offline common projection, using v2 original-coordinate cell centres for both arms."""
    height, width = image_hw
    count = len(disparity)
    if not count:
        return disparity.new_empty((0, height, width)), valid.new_empty((0, height, width))
    if disparity.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("disparity/validity grid mismatch")
    windows = geometry.windows.to(disparity)
    cols = torch.arange(width, device=disparity.device, dtype=disparity.dtype)[None, None] + .5
    rows = torch.arange(height, device=disparity.device, dtype=disparity.dtype)[None, :, None] + .5
    x = (cols - windows[:, 0, None, None]) / windows[:, 3, None, None]
    y = (rows - windows[:, 2, None, None]) / windows[:, 4, None, None]
    x, y = torch.broadcast_tensors(x, y)
    grid = torch.stack((x * 2 - 1, y * 2 - 1), -1)
    source_valid = valid & torch.isfinite(disparity)
    maps = F.grid_sample(disparity.masked_fill(~source_valid, 0)[:, None], grid, padding_mode="border", align_corners=False)[:, 0]
    weights = F.grid_sample(source_valid[:, None].to(disparity.dtype), grid, padding_mode="border", align_corners=False)[:, 0]
    observed = (x >= 0) & (x < 1) & (y >= 0) & (y < 1) & (weights >= 1 - 1e-5) & torch.isfinite(maps)
    return maps.masked_fill(~observed, 0), observed


def disparity_pair_metrics(reference: Tensor, reference_valid: Tensor, candidate: Tensor,
                            candidate_valid: Tensor, truth: Tensor, gt_valid: Tensor) -> dict:
    def scores(values, valid):
        selected = valid & gt_valid & torch.isfinite(values) & torch.isfinite(truth)
        errors = (values - truth).abs()[selected]
        pixels = len(errors)
        bad = (errors > 3.) & (errors > .05 * truth[selected].abs())
        total = float(errors.sum(dtype=torch.float64))
        return dict(pixels=pixels, epe_sum=total, d1_hits=int(bad.sum()),
                    epe=total / pixels if pixels else None, d1=float(bad.float().mean()) if pixels else None,
                    p95_abs_error=float(torch.quantile(errors.float(), .95)) if pixels else None)
    reference_valid = reference_valid & torch.isfinite(reference)
    candidate_valid = candidate_valid & torch.isfinite(candidate)
    common = reference_valid & candidate_valid
    return dict(partition=coverage_partition(reference_valid, candidate_valid, gt_valid),
        reference=scores(reference, reference_valid), candidate=scores(candidate, candidate_valid),
        common_reference=scores(reference, common), common_candidate=scores(candidate, common),
        reference_only=scores(reference, reference_valid & ~candidate_valid),
        candidate_only=scores(candidate, candidate_valid & ~reference_valid))
