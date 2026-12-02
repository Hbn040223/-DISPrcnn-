"""Fine-tune signed stereo boxes or calibrate deployed objectness to bilateral IoU."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from infer import ROOT, load_published_model
from edge_run_evidence import digest, source_info
from lightbackbone_stereo_yolo.anchorfree_training import training_forward_anchorfree
from lightbackbone_stereo_yolo.data.frame_dataset import KittiFrameDataset, build_frame_records
from lightbackbone_stereo_yolo.detection import paired_quality_calibration_loss
from lightbackbone_stereo_yolo.geometry import generate_point_locations, point_levels
from lightbackbone_stereo_yolo.training_metrics import evaluate_anchorfree_detector_frame


def configure_stage(model, config, stage, *, right_iou_weight=1., rank_weight=0., quality_targets="winners"):
    if stage not in ("right-box", "quality"):
        raise ValueError("repair stage must be right-box or quality")
    if not model.detector.one_to_one_enabled or model.detector.levels is None:
        raise ValueError("repair requires a complete checkpoint with both detection branches")
    if not 0 <= right_iou_weight < math.inf:
        raise ValueError("right IoU weight must be finite and nonnegative")
    if not 0 <= rank_weight < math.inf:
        raise ValueError("ranking weight must be finite and nonnegative")
    if quality_targets not in ("winners", "decoded"):
        raise ValueError("quality targets must be winners or decoded")
    if quality_targets == "decoded" and rank_weight:
        raise ValueError("decoded calibration does not use winner ranking")
    predictor = "boxes" if stage == "right-box" else "objectness"
    model.requires_grad_(False).eval()
    for level in model.detector.one_to_one_levels:
        selected = level.boxes[-1] if stage == "right-box" else getattr(level, predictor)
        selected.requires_grad_(True).train()
    mode = "signed" if stage == "right-box" else config.get("right_offset_mode", "legacy_clamp")
    model.right_offset_mode = mode
    return {
        "right_offset_mode": mode,
        "assignment_mode": config.get("assignment_mode", "legacy"),
        "box_supervision_mode": config.get("box_supervision_mode", "joint"),
        "left_iou_weight": config.get("left_iou_weight", 0.),
        "right_iou_weight": right_iou_weight if stage == "right-box" else 0.,
        "one_to_one_assignment_mode": config.get("one_to_one_assignment_mode", "legacy"),
        "one_to_one_score_target": "joint_iou" if stage == "quality" else config.get("one_to_one_score_target", "floor"),
        "car_left_only_supervision": config.get("car_left_only_supervision", "legacy"),
        "one_to_one_rank_weight": rank_weight if stage == "quality" else 0.,
        "quality_target_mode": quality_targets if stage == "quality" else "winners",
    }


def repair_step(model, sample, optimizer, config, device, *, dmax_roi=16, grad_clip=10.):
    optimizer.zero_grad(set_to_none=True)
    training_config = dict(config)
    quality_mode = training_config.pop("quality_target_mode", "winners")
    left = sample["left"].unsqueeze(0).to(device)
    right = sample["right"].unsqueeze(0).to(device)
    if quality_mode == "decoded":
        pyramid = model.encoder(left, right)
        prediction = model.detector(pyramid)
        locations = generate_point_locations(point_levels(pyramid), device)
        output = paired_quality_calibration_loss(
            {"objectness": prediction.objectness[0], "class_logits": prediction.class_logits[0],
             "box6": prediction.box6[0]}, locations,
            sample.get("detection_boxes6", sample["boxes6"]),
            sample.get("detection_classes", sample["classes"]), image_hw=left.shape[-2:],
            right_offset_mode=config["right_offset_mode"], ignore_mask=sample.get("detection_ignore_mask"),
        )
        zero = output["loss_obj"] * 0
        output.update(loss_total=output["loss_obj"], loss_box6=zero, loss_pair_iou=zero,
                      loss_right_iou=zero, one_to_one_positives=zero)
    else:
        output = training_forward_anchorfree(
            model.encoder, model.detector, model.instance_head, left, right, sample,
            dmax_roi, mask_weight=0., disparity_weight=0., **training_config,
        )
    loss = output["loss_total"]
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite detector repair loss")
    loss.backward()
    left_outputs = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ".boxes." in name:
            left_outputs.append((parameter, parameter[:4].detach().clone()))
            if parameter.grad is not None:
                parameter.grad[:4].zero_()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, grad_clip, error_if_nonfinite=True)
    updated = bool(norm > 0)
    if updated:
        optimizer.step()
        # AdamW decay also affects zero-gradient channels. Restore the frozen left outputs.
        with torch.no_grad():
            for parameter, original in left_outputs:
                parameter[:4].copy_(original)
    return {
        "updated": updated, "grad_norm": float(norm),
        "quality_positive_pairs": float(output.get("quality_positive_pairs", 0)),
        **{name: float(output[name].detach()) for name in (
            "loss_total", "loss_obj", "loss_box6", "loss_pair_iou", "loss_right_iou", "one_to_one_positives")},
    }


@torch.inference_mode()
def evaluate(model, dataset, device, score, nms_iou):
    model.eval()
    frames = []
    for sample in dataset:
        metrics = evaluate_anchorfree_detector_frame(
            model.encoder, model.detector,
            sample["left"].unsqueeze(0).to(device), sample["right"].unsqueeze(0).to(device), sample,
            score_threshold=score, right_offset_mode=model.right_offset_mode, paired_nms_iou=nms_iou,
        )
        frames.append({"frame_id": sample["frame_id"], **metrics})
    fields = ("target_count", "raw_dense_left_hits", "deployment_left_hits", "paired_hits",
              "post_nms_pairs", "paired_duplicate_predictions")
    totals = {name: sum(frame[name] for frame in frames) for name in fields}
    totals["paired_recall"] = totals["paired_hits"] / max(totals["target_count"], 1)
    totals["paired_precision"] = totals["paired_hits"] / max(totals["post_nms_pairs"], 1)
    return {"summary": totals, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "openstereo-source", "dataset-root", "train-json", "val-json", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", choices=("right-box", "quality"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--right-iou-weight", type=float, default=1.)
    parser.add_argument("--rank-weight", type=float, default=0., help="same-target ranking loss during quality calibration")
    parser.add_argument("--quality-targets", choices=("winners", "decoded"), default="winners")
    parser.add_argument("--grad-clip", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--checkpoint-interval", type=int, default=160)
    parser.add_argument("--score", type=float, default=.48)
    parser.add_argument("--nms-iou", type=float, default=.50)
    parser.add_argument("--right-box-mode", choices=("legacy", "visible_width8"))
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (800 if args.stage == "right-box" else 480)
    if steps < 1 or args.checkpoint_interval < 1:
        parser.error("steps and checkpoint interval must be positive")
    if not (0 < args.lr < math.inf and 0 <= args.weight_decay < math.inf
            and 0 < args.grad_clip < math.inf and 0 <= args.right_iou_weight < math.inf
            and 0 <= args.rank_weight < math.inf):
        parser.error("optimizer settings must be finite and within their valid ranges")
    if not (0 <= args.score <= 1 and 0 <= args.nms_iou <= 1):
        parser.error("score and NMS IoU must be in [0, 1]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA device requested but no CUDA device is available")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    model, bundle = load_published_model(args.weights, args.openstereo_source, device)
    if bundle["config"]["detector_variant"] != "stereo_yolo26_pan":
        parser.error("repair requires a stereo YOLO26 PAN checkpoint")
    original_mode = model.right_offset_mode
    config = configure_stage(model, bundle["config"], args.stage, right_iou_weight=args.right_iou_weight,
                             rank_weight=args.rank_weight, quality_targets=args.quality_targets)
    right_box_mode = args.right_box_mode or bundle["config"].get("right_box_mode", "legacy")
    dataset_args = {
        **bundle["normalization"], "right_box_mode": right_box_mode,
        "repair_car_supervision": bundle["config"].get("repair_car_supervision", False),
    }
    train_records = build_frame_records(args.dataset_root, args.train_json, require_files=True)
    val_records = build_frame_records(args.dataset_root, args.val_json, require_files=True)
    train = KittiFrameDataset(train_records, bundle["class_mapping"], **dataset_args)
    # Keep the published validation targets fixed when training-label geometry changes.
    val = KittiFrameDataset(val_records, bundle["class_mapping"], **bundle["normalization"])
    if not len(train) or not len(val):
        parser.error("training and validation splits must both contain frames")
    if {record.frame_id for record in train_records} & {record.frame_id for record in val_records}:
        parser.error("training and validation frame IDs overlap")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # Compare the original decoder with the repair decoder before any optimizer update.
    model.right_offset_mode = original_mode
    baseline = evaluate(model, val, device, args.score, args.nms_iou)
    model.right_offset_mode = config["right_offset_mode"]
    decoder_baseline = evaluate(model, val, device, args.score, args.nms_iou) if original_mode != model.right_offset_mode else baseline
    configure_stage(model, bundle["config"], args.stage, right_iou_weight=args.right_iou_weight,
                    rank_weight=args.rank_weight, quality_targets=args.quality_targets)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    frozen = {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if name not in trainable}
    frozen_left = {name: value[:4].detach().cpu().clone() for name, value in trainable.items() if ".boxes." in name}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=args.weight_decay)
    rng = random.Random(args.seed)
    order = []
    while len(order) < steps:
        epoch = list(range(len(train)))
        rng.shuffle(epoch)
        order.extend(epoch)
    order = order[:steps]
    protocol = {
        **source_info(ROOT, __file__, args.openstereo_source, args.weights),
        "stage": args.stage, "steps": steps, "seed": args.seed, "training_config": config,
        "train_sha256": digest(args.train_json), "val_sha256": digest(args.val_json),
        "train_frames": [record.frame_id for record in train_records],
        "val_frames": [record.frame_id for record in val_records],
        "frame_order": [train_records[index].frame_id for index in order],
        "trainable_parameters": list(trainable), "right_box_mode": right_box_mode,
        "validation_right_box_mode": "legacy",
        "frozen_left_output_channels": 4 if args.stage == "right-box" else 0,
        "optimizer": {"type": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay, "grad_clip": args.grad_clip},
        "evaluation": {"score": args.score, "paired_nms_iou": args.nms_iou, "scope": "detector-only"},
    }
    (args.output_dir / "run.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    updates = 0
    with (args.output_dir / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step, index in enumerate(order, 1):
            result = repair_step(model, train[index], optimizer, config, device,
                                 dmax_roi=bundle["dmax_roi"], grad_clip=args.grad_clip)
            updates += result["updated"]
            row = {"step": step, "frame_id": train_records[index].frame_id, **result}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step == 1 or step % 25 == 0 or step == steps:
                print(json.dumps(row), flush=True)
            if step % args.checkpoint_interval == 0 or step == steps:
                state = model.state_dict()
                changed = [name for name, value in frozen.items() if not torch.equal(value, state[name].detach().cpu())]
                changed.extend(name for name, value in frozen_left.items()
                               if not torch.equal(value, state[name][:4].detach().cpu()))
                if changed:
                    raise RuntimeError(f"frozen parameters or buffers changed: {changed}")
                payload = {key: value for key, value in bundle.items() if key != "optimizer"}
                payload["model"] = {name: value.detach().cpu() for name, value in state.items()}
                payload["config"] = {**bundle["config"], **config, "right_box_mode": right_box_mode}
                payload["detector_repair"] = {"protocol": protocol, "step": step, "updates": updates}
                destination = args.output_dir / f"step-{step:06d}.pt"
                temporary = destination.with_suffix(".pt.tmp")
                torch.save(payload, temporary)
                temporary.replace(destination)
    if not updates:
        raise RuntimeError("no repair optimizer updates received a nonzero gradient")
    final = evaluate(model, val, device, args.score, args.nms_iou)
    (args.output_dir / "evaluation.json").write_text(json.dumps({
        "original": baseline, "repair_decoder_before_training": decoder_baseline,
        "after_training": final, "updates": updates,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(destination), "validation": final["summary"], "updates": updates}), flush=True)


if __name__ == "__main__":
    main()
