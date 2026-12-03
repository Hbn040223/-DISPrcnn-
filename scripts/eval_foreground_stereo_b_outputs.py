"""Compare RB1 with REF on the same original-pixel GT and retain all missing coverage."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("route-dir", "reference-dir", "dataset-root", "split-json", "calibration-zip", "reference-weights", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument('--reference-kind',choices=('legacy','route'),default='legacy')
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids, disparity_pair_metrics, unique_group_matches
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256, source_manifest
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output as checked_output_dir
    from lightbackbone_stereo_yolo.training_metrics import _pairwise_iou
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2)
    output = checked_output_dir(ROOT, args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    payload = json.loads(args.split_json.read_text())
    images = {r["id"]: r for r in payload["images"]}
    by_frame = {}
    for annotation in payload["annotations"]:
        image = images[annotation["image_id"]]
        by_frame.setdefault(Path(image["file_name"]).stem, (image, []))[1].append(annotation)
    if len(by_frame) != 40:
        raise ValueError("the fixed Stereo40 cohort is required")
    bundle = torch.load(args.reference_weights, map_location="cpu", weights_only=True)
    group_map = {24: "person", 26: "vehicle", 27: "vehicle", 28: "vehicle"}
    ref_groups = {index: group_map[raw] for raw, index in bundle["class_mapping"].items() if raw in group_map}
    frames, error_buffers = [], {}

    def attach_field(gt_box, group, boxes, groups, scores, ids, delivered_ids, maps, validity):
        ious = _pairwise_iou(boxes, gt_box[None])[:, 0]
        associated = [i for i, g in enumerate(groups) if g == group and ious[i] >= .5]
        result = torch.zeros_like(maps[0]) if len(maps) else torch.zeros(height, width)
        valid = torch.zeros(height, width, dtype=torch.bool)
        position = {int(identity): i for i, identity in enumerate(delivered_ids)}
        # Confidence priority is fixed before reading pixel errors, never a GT best-error oracle.
        for index in sorted(associated, key=lambda i: (-scores[i], i)):
            if int(ids[index]) not in position:
                continue
            selected = position[int(ids[index])]
            fill = validity[selected] & ~valid
            result[fill] = maps[selected][fill]
            valid |= validity[selected]
        return result, valid, [int(ids[i]) for i in associated]

    with ZipFile(args.calibration_zip) as calibration, torch.inference_mode():
        for fid, (image, annotations) in sorted(by_frame.items()):
            route = json.loads((args.route_dir / (fid + ".json")).read_text())
            frontend = route["trace"]["candidates"]
            with np.load(args.route_dir / (fid + ".npz")) as d:
                a_geometry = RoiGeometry(torch.from_numpy(d["roi_windows"]), tuple(d['disparity_raw_px'].shape[-2:]))
                a_raw, a_valid = torch.from_numpy(d["disparity_raw_px"]), torch.from_numpy(d["foreground_valid"])
                a_ids = d["instance_ids"].tolist()
            if args.reference_kind=='legacy':
                with np.load(args.reference_dir / (fid + "-A1.npz")) as d:
                    r_raw, r_valid = torch.from_numpy(d["disparity"]), torch.from_numpy(d["foreground_validity"])
                    r_ids, r_scores = d["pair_ids"].tolist(), d["scores"].tolist()
                    r_boxes = torch.from_numpy(d["boxes_left"])
                    r_groups = tuple(ref_groups[int(c)] for c in d["classes"])
                    windows = torch.stack([torch.from_numpy(d["crop_" + name]) for name in ("c_l", "c_r", "y0", "c", "h_crop")], 1) if len(r_raw) else torch.empty(0, 5)
                    r_geometry = RoiGeometry(windows, (56, 56))
                r_delivered_ids=r_ids
            else:
                reference=json.loads((args.reference_dir/(fid+'.json')).read_text())['trace']['candidates']
                with np.load(args.reference_dir/(fid+'.npz')) as d:
                    r_raw,r_valid=torch.from_numpy(d['disparity_raw_px']),torch.from_numpy(d['foreground_valid'])
                    r_geometry=RoiGeometry(torch.from_numpy(d['roi_windows']),tuple(d['disparity_raw_px'].shape[-2:]))
                    r_delivered_ids=d['instance_ids'].tolist()
                r_ids=reference['model_instance_ids'];r_scores=reference['scores']
                r_boxes=torch.tensor(reference['boxes_original']).reshape(-1,4)
                r_groups=reference['target_groups']
            labels = np.array(Image.open(args.dataset_root / "training/instance" / (fid + ".png")), dtype=np.int64)
            truth = torch.from_numpy(np.array(Image.open(args.dataset_root / "training/disp_occ_0" / (fid + ".png")), dtype=np.float32) / 256.)
            ignore = torch.from_numpy(np.array(Image.open(args.dataset_root / image["ignore_mask_file"]), dtype=np.uint8) > 0)
            height, width = labels.shape
            cal = _rectified_calibration(calibration, fid)
            valid_gt = torch.isfinite(truth) & (truth - cal["cx_delta_px"] > 0) & ~ignore
            near_image = valid_gt & (cal["bf_px_m"] / (truth - cal["cx_delta_px"]) <= 10)
            x = torch.arange(width)[None] + .5
            geometric_right_fov = (x - truth >= 0) & (x - truth < width)
            a_maps, a_masks = project_foreground_grids(a_raw, a_valid, a_geometry, (height, width))
            r_maps, r_masks = project_foreground_grids(r_raw, r_valid, r_geometry, (height, width))
            a_boxes = torch.tensor(frontend["boxes_original"]).reshape(-1, 4)
            gt_boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                                    for a in annotations], dtype=torch.float32)
            gt_groups = tuple(group_map[a["category_id"]] for a in annotations)
            a_unique, a_ambiguous = unique_group_matches(_pairwise_iou(a_boxes, gt_boxes), frontend["target_groups"], gt_groups)
            r_unique, r_ambiguous = unique_group_matches(_pairwise_iou(r_boxes, gt_boxes), r_groups, gt_groups)
            frame = dict(frame_id=fid, frame_status=route["frame_status"], targets=[])
            frame.update(ambiguous_candidate_indices=a_ambiguous, ambiguous_reference_indices=r_ambiguous)
            for gt_index, annotation in enumerate(annotations):
                group = group_map[annotation["category_id"]]
                gt_mask = torch.from_numpy(labels == annotation["source_instance_value"])
                bbox = annotation["bbox"]
                box = torch.tensor([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]], dtype=torch.float32)
                ref, rv, ref_assoc = attach_field(box, group, r_boxes, r_groups, r_scores, r_ids, r_delivered_ids, r_maps, r_masks)
                cand, cv, cand_assoc = attach_field(box, group, a_boxes, frontend["target_groups"], frontend["scores"],
                    frontend["model_instance_ids"], a_ids, a_maps, a_masks)
                support = gt_mask & valid_gt
                near_support = gt_mask & near_image
                metrics = disparity_pair_metrics(ref, rv, cand, cv, truth, support)
                near_metrics = disparity_pair_metrics(ref, rv, cand, cv, truth, near_support)
                target = dict(source_instance_value=annotation["source_instance_value"], annotation_id=annotation["id"],
                    source_category=annotation["category_id"], group=group, gt_pixels=int(gt_mask.sum()),
                    reference_foreground_pixels=int((rv & gt_mask).sum()), candidate_foreground_pixels=int((cv & gt_mask).sum()),
                    right_fov_gt_pixels=int((support & geometric_right_fov).sum()),
                    right_unobservable_gt_pixels=int((support & ~geometric_right_fov).sum()),
                    associated_reference_ids=ref_assoc, associated_candidate_ids=cand_assoc,
                    unique_candidate_id=int(frontend["model_instance_ids"][a_unique[gt_index]]) if gt_index in a_unique else None,
                    unique_reference_id=int(r_ids[r_unique[gt_index]]) if gt_index in r_unique else None,
                    candidate_terminal_states={str(i): route["instance_status"][str(i)] for i in cand_assoc},
                    all_depth=metrics, near=near_metrics)
                frame["targets"].append(target)
                for scope, gt_pixels in (("all_depth", support), ("near", near_support)):
                    for field, prediction, valid in (("reference", ref, rv), ("candidate", cand, cv),
                        ("common_reference", ref, rv & cv), ("common_candidate", cand, rv & cv)):
                        selected = gt_pixels & valid
                        error_buffers.setdefault((group, scope, field), []).append((prediction - truth).abs()[selected])
            frames.append(frame)
            print("RB1-METRICS", fid, flush=True)
    summaries = {}
    for group in ("vehicle", "person", "two_wheeler"):
        targets = [t for f in frames for t in f["targets"] if t["group"] == group]
        summary = dict(gt=len(targets), gt_foreground_pixels=sum(t["gt_pixels"] for t in targets),
            reference_foreground_pixels=sum(t["reference_foreground_pixels"] for t in targets),
            candidate_foreground_pixels=sum(t["candidate_foreground_pixels"] for t in targets),
            reference_associated_gt=sum(bool(t["associated_reference_ids"]) for t in targets),
            candidate_associated_gt=sum(bool(t["associated_candidate_ids"]) for t in targets),
            unique_candidate_gt=sum(t["unique_candidate_id"] is not None for t in targets),
            unique_reference_gt=sum(t["unique_reference_id"] is not None for t in targets),
            candidate_gt_with_valid_disparity=sum(t["all_depth"]["candidate"]["pixels"] > 0 for t in targets),
            near_gt=sum(t["near"]["partition"]["gt_pixels"] > 0 for t in targets),
            near_gt_with_valid_disparity=sum(t["near"]["candidate"]["pixels"] > 0 for t in targets),
            right_fov_gt_pixels=sum(t["right_fov_gt_pixels"] for t in targets),
            right_unobservable_gt_pixels=sum(t["right_unobservable_gt_pixels"] for t in targets))
        for scope in ("all_depth", "near"):
            partition = {k: sum(t[scope]["partition"][k] for t in targets) for k in ("gt_pixels", "both", "reference_only", "candidate_only", "neither")}
            summary[scope] = dict(partition=partition)
            for field in ("reference", "candidate", "common_reference", "common_candidate"):
                pixels = sum(t[scope][field]["pixels"] for t in targets)
                total = sum(t[scope][field]["epe_sum"] for t in targets)
                bad = sum(t[scope][field]["d1_hits"] for t in targets)
                arrays = error_buffers.get((group, scope, field), [])
                errors = torch.cat(arrays) if arrays else torch.empty(0)
                summary[scope][field] = dict(pixels=pixels, epe=total / pixels if pixels else None,
                    d1=bad / pixels if pixels else None, p95_abs_error=float(torch.quantile(errors.float(), .95)) if len(errors) else None,
                    coverage=pixels / partition["gt_pixels"] if partition["gt_pixels"] else None)
        summaries[group] = summary
    report = dict(source=source_manifest(ROOT), route_protocol=json.loads((args.route_dir / "protocol.json").read_text()),
        source_split_sha256=file_sha256(args.split_json), projection="foreground-disparity-v2 common pixel-centre projection for both arms",
        raw_old_reference_protocol=("legacy range-dedup/Car foreground; unsupported foreground classes remain missing" if args.reference_kind=='legacy' else "saved foreground-disparity-v2 route; read-only source; same v2 projection"),
        comparison_paths=dict(reference=str(args.reference_dir),candidate=str(args.route_dir)),
        role="historical_mechanism", right_visibility="geometric FOV only; occlusion not certified",
        false_positives="reference_unknown; label completeness is not certified", confidence_selection="frontend score, not GT pixel error",
        summaries=summaries, frames=frames, final_acceptance=False)
    (output / "rb1-quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
