"""Copied common local scheduling/delivery logic; source Route A 23d84d4, no A imports or state."""
from __future__ import annotations
from dataclasses import asdict
from time import perf_counter
import torch

from .contracts import FrameForegroundDisparity, RoiGeometry
from .admission import decide_admission
from .coarse_match import build_coarse_evidence
from .local_adapter import make_local_crop, crop_geometry, grid_centres, local_matching_validity
from .preflight import file_sha256
from .probes import prepare_official_tensor
from .official_frontend import adapt_official_result
from ..local_disparity import RegularizedIDispHead
from ..local_aggregation import AttentionPyramid
from ..roi import sample_roi_feature


class LocalForegroundPipeline:
    def __init__(self, encoder, idisp, normalization, weights_hashes, device, frontend=None, *, grid_size=56):
        if grid_size not in (48,56): raise ValueError("supported grids: 48 or 56")
        self.grid_size = grid_size
        self.encoder, self.idisp = encoder.eval(), idisp.eval()
        self.normalization, self.weights_hashes, self.device = normalization, weights_hashes, device
        self.frontend, self.last_trace = frontend, {}
        self.mask_sampler = None  # opt-in exact-output implementation control
        self.stereo_right_only = False

    @torch.inference_mode()
    def run(self, frame, *, candidates=None, budget_s=.1):
        trace = dict(stages_ms={}, far_rejection_enabled=False, frontend_reused=candidates is not None,
                     confidence_kind="uncalibrated_posterior_peak")
        self.last_trace = trace
        if candidates is None:
            if self.frontend is None:
                raise ValueError("Route A needs its official frontend")
            start = perf_counter()
            try:
                candidates = self.frontend(frame)
            except Exception as error:
                message = type(error).__name__ + ": " + str(error)
                trace["runtime_error"] = message
                weights = dict(self.weights_hashes)
                if hasattr(self.frontend, "weights_sha256"):
                    weights["official_frontend"] = self.frontend.weights_sha256
                return FrameForegroundDisparity(frame_id=frame.frame_id, known_instance_ids=(),
                    processed_instance_ids=(), pending_instance_ids=(), failed_instance_ids=(), instance_ids=(),
                    source_classes=(), target_groups=(), disparity_raw_px=torch.empty(0, self.grid_size, self.grid_size),
                    foreground_valid=torch.empty(0, self.grid_size, self.grid_size, dtype=torch.bool),
                    roi_geometry=RoiGeometry(torch.empty(0, 5), (self.grid_size, self.grid_size)), admission_reason={}, instance_status={},
                    failure_reasons={}, arrival_time_s=frame.arrival_time_s, finished_time_s=perf_counter(),
                    budget_s=budget_s, protocol_id="route-b-native-fp32-mechanism-v1", weights_hashes=weights,
                    frame_failure_reason=message)
            trace["stages_ms"]["official_frontend"] = (perf_counter() - start) * 1000
        identities = tuple(candidates.model_instance_ids.cpu().tolist())
        trace["candidates"] = dict(model_instance_ids=list(identities),
            boxes_original=candidates.boxes_original.cpu().tolist(), scores=candidates.scores.cpu().tolist(),
            source_classes=candidates.source_classes.cpu().tolist(), target_groups=candidates.target_groups,
            stage_counts=candidates.stage_counts)
        states = {identity: "pending" for identity in identities}
        reasons = {identity: "UNCERTAIN" for identity in identities}
        errors, chosen = {}, []
        maps, masks, peaks, geometries = [], [], [], []

        def finish(error=None):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            values = [torch.stack(items).cpu() if items else torch.empty((0, self.grid_size, self.grid_size), dtype=dtype)
                      for items, dtype in ((maps, torch.float32), (masks, torch.bool), (peaks, torch.float32))]
            geometry = RoiGeometry(torch.stack(geometries).cpu() if geometries else torch.empty((0, 5)), (self.grid_size, self.grid_size))
            return FrameForegroundDisparity(frame_id=frame.frame_id, known_instance_ids=identities,
                processed_instance_ids=tuple(i for i in identities if states[i] != "pending"),
                pending_instance_ids=tuple(i for i in identities if states[i] == "pending"), failed_instance_ids=tuple(errors),
                instance_ids=tuple(identities[i] for i in chosen),
                source_classes=tuple(trace["candidates"]["source_classes"][i] for i in chosen),
                target_groups=tuple(candidates.target_groups[i] for i in chosen),
                disparity_raw_px=values[0], foreground_valid=values[1], confidence=values[2], roi_geometry=geometry,
                admission_reason=reasons, instance_status=states, failure_reasons=errors,
                arrival_time_s=frame.arrival_time_s, finished_time_s=perf_counter(), budget_s=budget_s,
                protocol_id="route-b-native-fp32-mechanism-v1", frame_failure_reason=error,
                weights_hashes={**self.weights_hashes, "official_frontend": candidates.weights_sha256})

        try:
            if candidates.frame_id != frame.frame_id:
                raise ValueError("candidate frame identity mismatch")
            if not identities and getattr(self, 'skip_empty_stereo', False):
                if self.frontend is not None and hasattr(self.frontend, 'pending_left'):
                    self.frontend.pending_left = None
                trace['empty_stereo_skipped'] = True
                return finish()
            start = perf_counter()
            from .rgb_transfer import prepare_stereo_inputs
            preparer = getattr(self, 'stereo_input_preparer', prepare_stereo_inputs)
            inputs = preparer(frame.left_rgb,frame.right_rgb,self.normalization,self.device,
                                           right_only=self.stereo_right_only)
            features = self.encoder(*inputs)
            trace["stages_ms"]["stereo_preprocess_encoder"] = (perf_counter() - start) * 1000
            if not identities:
                return finish()
            start = perf_counter()
            height, width = frame.image_geometry.original_hw
            fh, fw = features.p2_left.shape[-2:]
            grid = RoiGeometry(torch.tensor([[0., 0., 0., fw * 4., fh * 4.]], device=self.device), (fh, fw))
            foreground = (self.mask_sampler(candidates.masks,grid,device=self.device) if self.mask_sampler else
                torch.stack([mask.sample(grid)[0].to(self.device) if mask is not None else
                             torch.zeros((fh, fw), dtype=torch.bool, device=self.device) for mask in candidates.masks]))
            evidence = build_coarse_evidence(features.p2_left, features.p2_right, foreground, (height, width),
                                             frame.rectified_calibration, instance_ids=identities)
            owners, offsets = [], []
            for index, item in enumerate(evidence):
                decision = decide_admission(item)
                reasons[item.instance_id] = decision.reason
                if not decision.compute:
                    states[item.instance_id] = "skipped_far"
                elif not decision.localization_ready:
                    states[item.instance_id] = "localization_failed"
                    errors[item.instance_id] = item.failure_reason or "no_supported_right_window"
                else:
                    for offset in item.right_window_proposals:
                        owners.append(index)
                        offsets.append(offset)
            trace.update(coarse=[asdict(item) for item in evidence], window_owner_candidate_indices=owners,
                         window_shifts_raw_px=offsets)
            trace["stages_ms"]["coarse_admission"] = (perf_counter() - start) * 1000
            if not owners:
                return finish()
            start = perf_counter()
            count = len(owners)
            owner_tensor = torch.tensor(owners, device=self.device)
            crop = make_local_crop(candidates.boxes_original.to(self.device)[owner_tensor],
                torch.tensor(offsets, device=self.device), (height, width), grid_size=self.grid_size)
            geometry = crop_geometry(crop)
            sampled = [sample_roi_feature(getattr(features, name).expand(count, -1, -1, -1), origin, crop, stride)[0]
                       for name, origin, stride in (("p2_left", crop.c_l, 4), ("p2_right", crop.c_r, 4),
                                                   ("p3_left", crop.c_l, 8), ("p4_left", crop.c_l, 16))]
            xy_left, xy_right = grid_centres(geometry)
            spatial = ((xy_left[..., 0] >= 0) & (xy_left[..., 0] < width) & (xy_left[..., 1] >= 0) & (xy_left[..., 1] < height))[:, None]
            right_spatial = ((xy_right[..., 0] >= 0) & (xy_right[..., 0] < width) & (xy_right[..., 1] >= 0) & (xy_right[..., 1] < height))[:, None]
            prediction = self.idisp(sampled[0], sampled[1], AttentionPyramid(sampled[0], sampled[2], sampled[3]),
                                    crop, spatial, right_spatial_valid=right_spatial)
            foreground = (self.mask_sampler([candidates.masks[owner] for owner in owners],geometry,device=self.device)
                if self.mask_sampler else torch.stack([candidates.masks[owner].sample(geometry.select(k))[0].to(self.device)
                                                       for k, owner in enumerate(owners)]))
            valid = local_matching_validity(prediction.absolute, prediction.valid, foreground, geometry,
                                            (height, width), frame.rectified_calibration)
            support = valid.flatten(1).sum(1)
            quality = ((prediction.peak * valid).flatten(1).sum(1) / support.clamp_min(1)).masked_fill(support == 0, -torch.inf).cpu().tolist()
            selected = {}
            for k, owner in enumerate(owners):
                if owner not in selected or quality[k] > quality[selected[owner]]:
                    selected[owner] = k
            trace["selected_windows"] = selected
            for owner, k in selected.items():
                identity = identities[owner]
                if quality[k] == -float("inf"):
                    states[identity] = "matching_failed"
                    errors[identity] = "no_observable_finite_foreground_correspondence"
                else:
                    states[identity] = "delivered"
                    chosen.append(owner)
                    maps.append(prediction.absolute[k].masked_fill(~valid[k], 0))
                    masks.append(valid[k])
                    peaks.append(prediction.peak[k].masked_fill(~valid[k], 0))
                    geometries.append(geometry.windows[k])
            trace["stages_ms"]["local_sampling_idisp_selection"] = (perf_counter() - start) * 1000
            return finish()
        except Exception as error:
            message = type(error).__name__ + ": " + str(error)
            trace["runtime_error"] = message
            return finish(message)
