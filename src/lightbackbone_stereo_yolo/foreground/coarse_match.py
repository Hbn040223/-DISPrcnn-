"""Batched foreground epipolar search over the physically observable image support."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .admission import CoarseEvidence
from .contracts import RectifiedCalibration


def build_coarse_evidence(left: Tensor, right: Tensor, foreground_on_features: Tensor,
                          image_hw: tuple[int, int], calibration: RectifiedCalibration, *,
                          instance_ids: tuple[int, ...], feature_stride: int = 4,
                          points_per_instance: int = 64, row_chunk_size: int = 0) -> list[CoarseEvidence]:
    """No fixed depth interval, centre-only crop, calibrated risk claim or FAR decision.

    Foreground masks already refer to feature pixel centres. Quantile samples
    and four spatial extrema retain broad support; zero/tiny support is an
    explicit localization failure. One batched metadata transfer follows all
    correlation/selection work. Returned shifts require local-window validation.
    """
    if type(row_chunk_size) is not int or row_chunk_size < 0:
        raise ValueError("row_chunk_size must be a nonnegative integer")
    if left.ndim != 4 or left.shape[0] != 1 or left.shape != right.shape:
        raise ValueError("equal single-frame NCHW stereo features required")
    if not 8 <= points_per_instance <= 64 or feature_stride <= 0:
        raise ValueError("coarse probe supports 8..64 samples and positive feature stride")
    count, height, width = foreground_on_features.shape
    if count != len(instance_ids) or (height, width) != tuple(left.shape[-2:]) or foreground_on_features.dtype != torch.bool:
        raise ValueError("foreground masks must align with feature grids and identities")
    if not count:
        return []
    if width < 2:
        return [CoarseEvidence(i, (), 0, "insufficient", {}, None, None, False, (), "no_observable_horizontal_support")
                for i in instance_ids]
    device = left.device
    flat = torch.arange(height * width, device=device)
    ys, xs = flat // width, flat % width
    image_h, image_w = image_hw
    physical_left = ((xs.float() + .5) * feature_stride < image_w) & ((ys.float() + .5) * feature_stride < image_h)
    active = foreground_on_features.to(device).flatten(1) & physical_left[None]
    counts = active.sum(1)
    cumulative = active.long().cumsum(1).contiguous()
    fractions = torch.linspace(0, 1, points_per_instance - 4, device=device)
    ranks = (((counts - 1).clamp_min(0)[:, None] * fractions[None]).long() + 1).contiguous()
    indices = torch.searchsorted(cumulative, ranks).clamp_max(height * width - 1)
    extrema = []
    for coord in (xs, -xs, ys, -ys):
        priority = torch.where(active, coord[None].expand(count, -1), height * width + 1)
        extrema.append(priority.argmin(1))
    indices = torch.cat((indices, torch.stack(extrema, 1)), 1).sort(1).values
    unique = torch.ones_like(indices, dtype=torch.bool)
    unique[:, 1:] = indices[:, 1:] != indices[:, :-1]
    support = active.gather(1, indices) & unique
    point_y, point_x = indices // width, indices % width
    sampled_left = F.normalize(left[0].float(), dim=0).permute(1, 2, 0).reshape(-1, left.shape[1])[indices]
    right_map = F.normalize(right[0].float(), dim=0).permute(1, 0, 2)
    if row_chunk_size:
        parts = []
        for start in range(0, count, row_chunk_size):
            stop = min(start + row_chunk_size, count)
            parts.append(torch.einsum("nkc,nkcw->nkw", sampled_left[start:stop], right_map[point_y[start:stop]]))
        correlation_by_x = torch.cat(parts, 0)
    else:
        right_rows = right_map[point_y]
        correlation_by_x = torch.einsum("nkc,nkcw->nkw", sampled_left, right_rows)
    offsets = torch.arange(1 - width, width, device=device)
    right_x = point_x[:, :, None] - offsets[None, None]
    valid = ((right_x >= 0) & (right_x < width)
             & ((right_x.float() + .5) * feature_stride < image_w)
             & (offsets.float()[None, None] * feature_stride > calibration.delta_cx_px)
             & support[:, :, None])
    correlations = correlation_by_x.gather(2, right_x.clamp(0, width - 1))
    supporting = valid.sum(1)
    scores = (correlations * valid).sum(1) / supporting.clamp_min(1)
    scores = scores.masked_fill(supporting < 8, -torch.inf)
    best_value, best_index = scores.max(1)
    separated = (offsets[None] - offsets[best_index, None]).abs() > 1
    second_value, second_index = scores.masked_fill(~separated, -torch.inf).max(1)
    # This is the single bulk CPU transfer for all scalar evidence in the frame.
    metadata = torch.stack((offsets[best_index].float() * feature_stride, best_value,
        offsets[second_index].float() * feature_stride, second_value, support.sum(1).float(),
        supporting.gather(1, best_index[:, None])[:, 0].float()), 1).detach().cpu().tolist()
    minimum_bin = int(torch.floor(torch.tensor(calibration.delta_cx_px / feature_stride)).item()) + 1
    result = []
    for instance_id, row in zip(instance_ids, metadata):
        best, score, second, runner, total_support, peak_support = row
        failure, proposals = None, ()
        if total_support < 8 or score == -float("inf"):
            failure = "insufficient_foreground_support"
        elif score <= 0:
            failure = "weak_or_absent_correspondence"
        else:
            proposals = (best,)
            if runner > 0 and score - runner < .02:
                proposals += (second,)
        endpoint = bool(proposals) and (best / feature_stride in (minimum_bin, width - 1))
        status = "insufficient" if not proposals else "endpoint" if endpoint else "unverified"
        result.append(CoarseEvidence(instance_id, proposals, int(total_support), status,
            dict(peak_score=score if score != -float("inf") else None,
                 runner_up_score=runner if runner != -float("inf") else None,
                 peak_point_support=int(peak_support), feature_stride_px=feature_stride,
                 sampling_budget=points_per_instance, sampling_kind="spatial_quantiles_plus_extrema",
                 score_is_probability=False, observable_search_raw_px=(minimum_bin * feature_stride, (width - 1) * feature_stride)),
            None, None, False, proposals, failure))
    return result
