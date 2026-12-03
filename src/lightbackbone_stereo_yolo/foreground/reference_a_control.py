"""Official left frontend plus independent, strictly loaded stereo modules."""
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
from ..lightstereo_encoder import LightStereoFeatureEncoder, build_lightstereo_backbone
from ..local_disparity import RegularizedIDispHead
from ..local_aggregation import AttentionPyramid
from ..roi import sample_roi_feature


class OfficialFrontend:
    def __init__(self, weights, device):
        from ultralytics import YOLO, __version__
        if __version__ != "8.4.225":
            raise ValueError("official frontend version is not the frozen version")
        self.model, self.device = YOLO(str(weights)), device
        self.weights_sha256 = file_sha256(weights)

    def __call__(self, frame):
        tensor, geometry = prepare_official_tensor(frame.left_rgb.permute(1, 2, 0).cpu().numpy(), "native")
        result = self.model.predict(tensor.to(self.device), imgsz=tuple(tensor.shape[-2:]),
            device=str(self.device), nms=False, conf=.25, max_det=300, classes=[0, 1, 2, 3, 5, 7],
            retina_masks=False, rect=False, save=False, verbose=False)[0]
        if not self.model.predictor.model.model.model[-1].end2end:
            raise RuntimeError("requested one-to-one head was not selected")
        return adapt_official_result(result, geometry, frame_id=frame.frame_id, weights_sha256=self.weights_sha256)


class RouteA:
    def __init__(self, encoder, idisp, normalization, weights_hashes, device, frontend=None):
        self.encoder, self.idisp = encoder.eval(), idisp.eval()
        self.normalization, self.weights_hashes, self.device = normalization, weights_hashes, device
        self.frontend, self.last_trace = frontend, {}

    @classmethod
    def from_checkpoint(cls, weights, openstereo_source, device, *, frontend=None):
        digest = file_sha256(weights)
        if digest != "dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095":
            raise ValueError("unexpected stereo initialization checkpoint")
        bundle = torch.load(weights, map_location="cpu", weights_only=True)
        config = bundle["config"]
        if config["roi_sampling"] != "fixed_56" or bundle["dmax_roi"] != 16:
            raise ValueError("Route A first probe freezes 56-grid/33-bin geometry")
        channels = config["adapter_channels"]
        encoder = LightStereoFeatureEncoder(build_lightstereo_backbone(openstereo_source,
            encoder_backbone=config["encoder_backbone"]), channels)
        head = RegularizedIDispHead(channels, 16, cost_backend="bmm")
        for module, prefix in ((encoder, "encoder."), (head, "instance_head.idisp.")):
            module.load_state_dict({k[len(prefix):]: v for k, v in bundle["model"].items() if k.startswith(prefix)}, strict=True)
        head.force_fp32_aggregation = True
        # The old detector, old Mask and optimizer are never constructed.
        return cls(encoder.to(device), head.to(device), bundle["normalization"],
                   {"stereo_reference": digest}, device, frontend)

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
                    source_classes=(), target_groups=(), disparity_raw_px=torch.empty(0, 56, 56),
                    foreground_valid=torch.empty(0, 56, 56, dtype=torch.bool),
                    roi_geometry=RoiGeometry(torch.empty(0, 5), (56, 56)), admission_reason={}, instance_status={},
                    failure_reasons={}, arrival_time_s=frame.arrival_time_s, finished_time_s=perf_counter(),
                    budget_s=budget_s, protocol_id="route-a-native-fp32-mechanism-v1", weights_hashes=weights,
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
            values = [torch.stack(items).cpu() if items else torch.empty((0, 56, 56), dtype=dtype)
                      for items, dtype in ((maps, torch.float32), (masks, torch.bool), (peaks, torch.float32))]
            geometry = RoiGeometry(torch.stack(geometries).cpu() if geometries else torch.empty((0, 5)), (56, 56))
            return FrameForegroundDisparity(frame_id=frame.frame_id, known_instance_ids=identities,
                processed_instance_ids=tuple(i for i in identities if states[i] != "pending"),
                pending_instance_ids=tuple(i for i in identities if states[i] == "pending"), failed_instance_ids=tuple(errors),
                instance_ids=tuple(identities[i] for i in chosen),
                source_classes=tuple(trace["candidates"]["source_classes"][i] for i in chosen),
                target_groups=tuple(candidates.target_groups[i] for i in chosen),
                disparity_raw_px=values[0], foreground_valid=values[1], confidence=values[2], roi_geometry=geometry,
                admission_reason=reasons, instance_status=states, failure_reasons=errors,
                arrival_time_s=frame.arrival_time_s, finished_time_s=perf_counter(), budget_s=budget_s,
                protocol_id="route-a-native-fp32-mechanism-v1", frame_failure_reason=error,
                weights_hashes={**self.weights_hashes, "official_frontend": candidates.weights_sha256})

        try:
            if candidates.frame_id != frame.frame_id:
                raise ValueError("candidate frame identity mismatch")
            start = perf_counter()
            mean = torch.tensor(self.normalization["mean"])[:, None, None]
            std = torch.tensor(self.normalization["std"])[:, None, None]
            inputs = [((image.cpu().float() / 255. - mean) / std)[None].to(self.device)
                      for image in (frame.left_rgb, frame.right_rgb)]
            features = self.encoder(*inputs)
            trace["stages_ms"]["stereo_preprocess_encoder"] = (perf_counter() - start) * 1000
            if not identities:
                return finish()
            start = perf_counter()
            height, width = frame.image_geometry.original_hw
            fh, fw = features.p2_left.shape[-2:]
            grid = RoiGeometry(torch.tensor([[0., 0., 0., fw * 4., fh * 4.]], device=self.device), (fh, fw))
            foreground = torch.stack([mask.sample(grid)[0].to(self.device) if mask is not None else
                                      torch.zeros((fh, fw), dtype=torch.bool, device=self.device) for mask in candidates.masks])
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
                torch.tensor(offsets, device=self.device), (height, width))
            geometry = crop_geometry(crop)
            sampled = [sample_roi_feature(getattr(features, name).expand(count, -1, -1, -1), origin, crop, stride)[0]
                       for name, origin, stride in (("p2_left", crop.c_l, 4), ("p2_right", crop.c_r, 4),
                                                   ("p3_left", crop.c_l, 8), ("p4_left", crop.c_l, 16))]
            xy_left, xy_right = grid_centres(geometry)
            spatial = ((xy_left[..., 0] >= 0) & (xy_left[..., 0] < width) & (xy_left[..., 1] >= 0) & (xy_left[..., 1] < height))[:, None]
            right_spatial = ((xy_right[..., 0] >= 0) & (xy_right[..., 0] < width) & (xy_right[..., 1] >= 0) & (xy_right[..., 1] < height))[:, None]
            prediction = self.idisp(sampled[0], sampled[1], AttentionPyramid(sampled[0], sampled[2], sampled[3]),
                                    crop, spatial, right_spatial_valid=right_spatial)
            foreground = torch.stack([candidates.masks[owner].sample(geometry.select(k))[0].to(self.device)
                                      for k, owner in enumerate(owners)])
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
