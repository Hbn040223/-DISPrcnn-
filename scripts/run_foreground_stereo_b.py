"""Fixed-cohort live Route B acquisition, with explicit complete/failed and late-frame ledgers."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-weights", type=Path, required=True)
    parser.add_argument("--frontend-weights", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--calibration-zip", type=Path, required=True)
    parser.add_argument("--frames", help="explicit fixed smoke identities; omitted means the frozen 40 Stereo frames")
    parser.add_argument('--mask-metadata-batch',action='store_true',help='exact-output metadata transfer optimization; weights/search unchanged')
    parser.add_argument('--skip-unused-left-transfer',action='store_true',help='reuse cached left backbone without an unused second RGB transfer')
    args = parser.parse_args()
    from lightbackbone_stereo_yolo.foreground.preflight import source_manifest, file_sha256
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output as checked_output_dir
    output = checked_output_dir(ROOT, args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for variable, directory in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib"),
                                 ("TORCH_HOME", "torch"), ("HF_HOME", "huggingface")):
        os.environ[variable] = str(output / "cache" / directory)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame, ImageGeometry, RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from diagnose_pred_roi import _rectified_calibration

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    rows = [r for r in manifest if r["dataset"] == "KITTI_Stereo2015"]
    if len(rows) != 40:
        raise ValueError("frozen Stereo40 cohort required")
    if args.frames:
        chosen = args.frames.split(",")
        rows = [next(r for r in rows if r["canonical_frame_id"] == fid) for fid in chosen]
    decoded = []
    with ZipFile(args.calibration_zip) as archive:
        for row in rows:
            rgb = [torch.from_numpy(np.array(Image.open(row[view]).convert("RGB"))).permute(2, 0, 1) for view in ("left", "right")]
            cal = _rectified_calibration(archive, row["canonical_frame_id"])
            decoded.append((row["canonical_frame_id"], rgb, RectifiedCalibration(cal["bf_px_m"], cal["cx_delta_px"])))
    route = RouteB.from_weights(args.frontend_weights, args.reference_weights, device, args.candidate)
    route.stereo_right_only=args.skip_unused_left_transfer
    if args.mask_metadata_batch:
        from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
        route.mask_sampler=sample_candidate_masks
    protocol = dict(source=source_manifest(ROOT), argv=sys.argv, shared_gpu=True,
        gpu_before=subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader"], text=True),
        frontend_sha256=file_sha256(args.frontend_weights), stereo_reference_sha256=file_sha256(args.reference_weights),
        old_detector_executed=False, old_mask_executed=False, optimizer_created=False,
        shared_detection_backbone=True, right_detection_head=False, candidate_sha256=file_sha256(args.candidate),
        mask_metadata_batch=args.mask_metadata_batch,
        skip_unused_left_transfer=args.skip_unused_left_transfer,
        original_input_field=True, top_crop_px=0, precision="fp32", local_grid=56, residual_bins=33,
        far_rejection_enabled=False, boundary="decoded RGB through original-unit foreground disparity copied to CPU",
        queued_stream_acceptance=False, final_quality_acceptance=False, fixed_frames=[x[0] for x in decoded])
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    # Two warm-ups use the same first frame and are excluded from measured rows.
    def make_frame(item):
        fid, rgb, cal = item
        return StereoFrame(fid, *rgb, cal, perf_counter(), ImageGeometry(tuple(rgb[0].shape[-2:]), tuple(rgb[0].shape[-2:]), (1., 1.), (0., 0.)))
    for _ in range(2):
        warmup = route.run(make_frame(decoded[0]))
        if warmup.frame_status == "failed":
            raise RuntimeError("Route B warm-up failed: " + str(warmup.frame_failure_reason))
    results = []
    for item in decoded:
        frame = make_frame(item)
        start = frame.arrival_time_s
        result = route.run(frame)
        service = (perf_counter() - start) * 1000
        fields = asdict(result)
        for name in ("disparity_raw_px", "foreground_valid", "confidence", "roi_geometry"):
            fields.pop(name)
        fields.update(frame_status=result.frame_status, deadline_status=result.deadline_status,
                      service_ms=service, trace=route.last_trace)
        np.savez_compressed(output / (frame.frame_id + ".npz"), disparity_raw_px=result.disparity_raw_px.numpy(),
            foreground_valid=result.foreground_valid.numpy(), confidence=result.confidence.numpy() if result.confidence is not None else np.empty(0),
            roi_windows=result.roi_geometry.windows.numpy(), instance_ids=np.array(result.instance_ids))
        (output / (frame.frame_id + ".json")).write_text(json.dumps(fields, indent=2, allow_nan=False) + "\n")
        results.append(fields)
        print("RB1", frame.frame_id, result.frame_status, "known", len(result.known_instance_ids),
              "delivered", len(result.instance_ids), "failed", len(result.failed_instance_ids), round(service, 2), flush=True)
        if result.frame_status == "failed":
            break
    summary = dict(frames=len(results), expected=len(decoded), complete=sum(r["frame_status"] == "complete" for r in results),
        failed=sum(r["frame_status"] == "failed" for r in results),
        instance_failures=sum(len(r["failed_instance_ids"]) for r in results),
        known_instances=sum(len(r["known_instance_ids"]) for r in results),
        delivered_instances=sum(len(r["instance_ids"]) for r in results),
        service_p50_ms=float(np.percentile([r["service_ms"] for r in results], 50)),
        service_p95_ms=float(np.percentile([r["service_ms"] for r in results], 95)),
        shared_gpu=True, queued_stream_acceptance=False, quality_acceptance=False, rows=results)
    (output / "rb1-run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "rows"}, indent=2))
    return 0 if summary["complete"] == len(decoded) else 1


if __name__ == "__main__":
    raise SystemExit(main())
