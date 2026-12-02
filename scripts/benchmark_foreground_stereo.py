"""C0 full-cohort A/A and COST0 component acquisition; never a deployment acceptance run."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lightbackbone_stereo_yolo.foreground.preflight import checked_output_dir, file_sha256, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ref-aa", "components"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs/v2-050/formal/best_r2.pt")
    parser.add_argument("--weights-seg", type=Path)
    parser.add_argument("--weights-det", type=Path)
    parser.add_argument("--openstereo-source", type=Path, required=True)
    parser.add_argument("--calibration-zip", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--archived-anchor", type=Path)
    args = parser.parse_args()
    output_dir = checked_output_dir(ROOT, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    for variable, subdir in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib"),
                             ("TORCH_HOME", "torch"), ("HF_HOME", "huggingface"), ("XDG_CACHE_HOME", "xdg")):
        os.environ[variable] = str(cache / subdir)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor, compare_snapshots, ModuleIntervals
    from infer import load_published_model
    from benchmark_edge_stream import infer_frame
    from diagnose_pred_roi import _rectified_calibration

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this acquisition protocol requires CUDA; CPU cannot substitute its cost result")
    if file_sha256(args.weights) != "dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095":
        raise RuntimeError("REF reference checkpoint hash mismatch")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    stereo_rows = [row for row in rows if row["dataset"] == "KITTI_Stereo2015"]
    if len(stereo_rows) != 40:
        raise ValueError("C0/COST0 requires the frozen 40-frame historical Stereo cohort")
    # Decode once: wall-clock results start with decoded RGB and include actual CPU delivery.
    frames, decoded_manifest = {}, []
    for row in rows:
        images = []
        record = dict(row)
        for view in ("left", "right"):
            with Image.open(row[view]) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            actual = sha256(rgb.tobytes()).hexdigest()
            expected = row.get(view + "_decoded_sha256")
            if expected is not None and actual != expected:
                raise RuntimeError("decoded image hash mismatch: " + row[view])
            record[view + "_decoded_sha256"] = actual
            images.append(Image.fromarray(rgb))
        record["hash_verification"] = "redecoded_this_run"
        decoded_manifest.append(record)
        frames[row["dataset"], row["canonical_frame_id"]] = images

    def write(name, payload):
        (output_dir / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    def gpu_state():
        return subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
                                        "--format=csv,noheader"], text=True).strip()

    def new_reference():
        model, bundle = load_published_model(args.weights, args.openstereo_source, device,
            score=.48, topk=500, apply_paired_nms=True, paired_nms_iou=.5, mask_threshold=None,
            near10_mode="range-dedup", near10_prefilter_m=15., near10_mask_iou=.5,
            near10_review_box_iou=.45, idisp_cost_backend="bmm", crop_top_px=0)
        model.instance_head.idisp.force_fp32_aggregation = True
        return model, bundle

    def get_frame(row, calibration):
        images = frames[row["dataset"], row["canonical_frame_id"]]
        cal = _rectified_calibration(calibration, row["canonical_frame_id"])
        return (*images, (cal["bf_px_m"], cal["cx_delta_px"]))

    def snapshot(result, route):
        values = {name: getattr(result, name).detach().cpu().numpy()
                  for name in ("pair_ids", "boxes_left", "boxes_right", "scores", "classes", "mask_logits",
                               "mask_validity", "disparity", "validity", "foreground_validity")}
        values.update({"stage_" + name: pair.indices.cpu().numpy() for name, pair in route.items()
                       if hasattr(pair, "indices") and hasattr(pair, "boxes6")})
        if result.crop is not None:
            values.update({"crop_" + name: getattr(result.crop, name).cpu().numpy()
                           for name in ("c_l", "c_r", "c", "y0", "h_crop", "w_roi", "h_roi")})
        return values

    write("acquisition.json", dict(mode=args.mode, source=source_manifest(ROOT), argv=sys.argv,
        shared_gpu=True, gpu_before=gpu_state(), precision="fp32", tf32=False, top_crop_px=0,
        boundary="decoded RGB through synchronized output copied to CPU; no arrival queue",
        deployment_acceptance=False, manifest_sha256=file_sha256(args.manifest),
        budget=dict(reference_passes=2 if args.mode == "ref-aa" else 1,
                    stereo_frames=40, official_frames=len(rows), warmups_per_arm=2,
                    threshold_sweep=False, training=False)))
    (output_dir / "dataset-manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decoded_manifest))

    with torch.inference_mode(), ZipFile(args.calibration_zip) as calibration:
        if args.mode == "ref-aa":
            comparisons, anchor_report = [], None
            for pass_id in (1, 2):
                model, bundle = new_reference()
                for row in stereo_rows:
                    fid = row["canonical_frame_id"]
                    result, route, _ = infer_frame(model, get_frame(row, calibration), bundle["normalization"],
                                                   device, "fp32", trace=True)
                    values = snapshot(result, route)
                    path = output_dir / (fid + "-A1.npz")
                    if pass_id == 1:
                        np.savez_compressed(path, **values)
                        if fid == "000005_10" and args.archived_anchor:
                            anchor = json.loads(args.archived_anchor.read_text())
                            checks = {name: sha256(values[name].tobytes()).hexdigest() == digest
                                      for name, digest in anchor["fingerprint"].items()
                                      if name in values and isinstance(digest, str)}
                            anchor_report = dict(frame_id=fid, hash_checks=checks,
                                                 all_compared_fields_exact=all(checks.values()))
                    else:
                        with np.load(path) as reference:
                            comparisons.append(dict(frame_id=fid, **compare_snapshots(dict(reference), values)))
                    print("REF-AA", pass_id, fid, flush=True)
                del model
                torch.cuda.empty_cache()
            write("ref-aa.json", dict(frames=len(comparisons), all_exact=all(r["exact"] for r in comparisons),
                                       rows=comparisons, archived_anchor=anchor_report, gpu_after=gpu_state(),
                                       scope="40-frame legacy protocol compatibility, not new-task quality acceptance"))
            return 0 if all(r["exact"] for r in comparisons) else 1

        # Reuse the existing synchronous stage instrumentation for REF, preserving its original nesting.
        if args.weights_seg is None or args.weights_det is None:
            raise ValueError("components requires both fixed official checkpoints")
        from ultralytics import YOLO, __version__
        from ultralytics.utils import SETTINGS
        SETTINGS.update(dict(weights_dir=str(output_dir / "assets"), runs_dir=str(output_dir / "runs"),
                             datasets_dir=str(output_dir / "datasets"), sync=False))
        arms = (("COST-SEG-NATIVE", args.weights_seg, "native"),
                ("COST-SEG-640", args.weights_seg, "long640"),
                ("COST-DET-NATIVE", args.weights_det, "native"))
        official_config = dict(nms=False, conf=.25, max_det=300, verbose=False, save=False,
                               half=False, retina_masks=False, device=str(device), rect=False,
                               classes=[0, 1, 2, 3, 5, 7])
        model, bundle = new_reference()
        for _ in range(2):
            infer_frame(model, get_frame(stereo_rows[0], calibration), bundle["normalization"], device, "fp32")
        official_models = {str(path): YOLO(str(path)) for path in (args.weights_seg, args.weights_det)}
        asset_hashes = {str(path): file_sha256(path) for path in (args.weights_seg, args.weights_det)}
        for arm, weights, input_mode in arms:
            official = official_models[str(weights)]
            tensor, _ = prepare_official_tensor(np.asarray(next(iter(frames.values()))[0]), input_mode)
            tensor = tensor.to(device)
            for _ in range(2):
                official.predict(tensor, imgsz=tuple(tensor.shape[-2:]), **official_config)
            torch.cuda.synchronize(device)
        measurements = []
        # Interleave conditions on each decoded frame so changing co-tenancy is visible rather than
        # being mistaken for the architecture difference. Object rows have no legacy REF protocol.
        for row in rows:
            if row["dataset"] == "KITTI_Stereo2015":
                torch.cuda.synchronize(device)
                start = perf_counter()
                with ModuleIntervals({"original_mask_head": model.instance_head.mask}, device) as intervals:
                    _, _, timing = infer_frame(model, get_frame(row, calibration), bundle["normalization"], device,
                                                "fp32", trace=True, stage_timing=True)
                measurements.append(dict(arm="REF-050", dataset=row["dataset"], frame_id=row["canonical_frame_id"],
                    service_ms=(perf_counter() - start) * 1000, timings=timing, module_intervals=intervals.summary()))
            for arm, weights, input_mode in arms:
                official = official_models[str(weights)]
                torch.cuda.synchronize(device)
                start = perf_counter()
                rgb = np.asarray(frames[row["dataset"], row["canonical_frame_id"]][0])
                tensor, geometry = prepare_official_tensor(rgb, input_mode)
                tensor = tensor.to(device)
                head = official.predictor.model.model.model[-1]
                modules = {"official_head_inclusive": head}
                if hasattr(head, "proto"):
                    modules["official_mask_prototype"] = head.proto
                with ModuleIntervals(modules, device) as intervals:
                    result = official.predict(tensor, imgsz=tuple(tensor.shape[-2:]), **official_config)[0]
                head = official.predictor.model.model.model[-1]
                actual_head = "one_to_one" if head.end2end else "one_to_many"
                if actual_head != "one_to_one":
                    raise RuntimeError("requested one-to-one inference did not select the actual one-to-one head")
                boxes = result.boxes.data.cpu()
                masks = None if result.masks is None else result.masks.cpu()
                torch.cuda.synchronize(device)
                original_boxes = boxes[:, :4].clone()
                original_boxes[:, (0, 2)] /= geometry.scale_xy[0]
                original_boxes[:, (1, 3)] /= geometry.scale_xy[1]
                original_boxes[:, (0, 2)].clamp_(0, rgb.shape[1])
                original_boxes[:, (1, 3)].clamp_(0, rgb.shape[0])
                arrays = dict(boxes_original=original_boxes.numpy(), boxes_model=boxes.numpy())
                if masks is not None:
                    crops = list(masks.crops())
                    arrays["mask_crops_xyxy"] = np.asarray([xyxy for xyxy, _ in crops])
                    arrays.update({"mask_" + str(i): np.asarray(mask) for i, (_, mask) in enumerate(crops)})
                elapsed = (perf_counter() - start) * 1000
                item = dict(arm=arm, dataset=row["dataset"], frame_id=row["canonical_frame_id"],
                    service_ms=elapsed, input_nchw=list(tensor.shape), geometry=asdict(geometry),
                    requested_head="one_to_one", actual_head=actual_head, ultralytics=__version__,
                    weights_sha256=asset_hashes[str(weights)], task_incomplete=arm == "COST-DET-NATIVE",
                    classes=boxes[:, 5].tolist(), scores=boxes[:, 4].tolist(), boxes_original=original_boxes.tolist(),
                    prediction_count=len(boxes), capacity_reached=len(boxes) >= 300,
                    capacity_truncation_status="unverified_before_class_and_empty_mask_filter",
                    selected_source_classes=official_config["classes"],
                    framework_speed_ms=result.speed, module_intervals=intervals.summary(),
                    quality_status="unverified_until_RA0_label_and_mask_audit",
                    mask_kind="binary" if masks is not None else None,
                    mask_storage="box_local" if masks is not None and hasattr(masks, "local") else "dense_binary",
                    mask_shape=list(masks.shape) if masks is not None else None)
                measurements.append(item)
                np.savez_compressed(output_dir / (arm + "-" + row["dataset"] + "-" + row["canonical_frame_id"] + ".npz"), **arrays)
                print(arm, row["canonical_frame_id"], len(boxes), round(elapsed, 2), flush=True)
        summaries = {}
        for arm in ("REF-050", *(arm for arm, _, _ in arms)):
            values = [r["service_ms"] for r in measurements if r["arm"] == arm]
            summaries[arm] = dict(samples=len(values), p50_ms=float(np.percentile(values, 50)),
                                   p95_ms=float(np.percentile(values, 95)))
            same_stereo = [r["service_ms"] for r in measurements if r["arm"] == arm and r["dataset"] == "KITTI_Stereo2015"]
            summaries[arm]["same_stereo40"] = dict(samples=len(same_stereo),
                p50_ms=float(np.percentile(same_stereo, 50)), p95_ms=float(np.percentile(same_stereo, 95)))
        write("cost-preflight.json", dict(shared_gpu=True, deployment_acceptance=False,
            quality_acceptance=False, summaries=summaries, rows=measurements, gpu_after=gpu_state(),
            next_step="RA0 offline quality audit; no deployment timing or B/training decision from contended timing"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
