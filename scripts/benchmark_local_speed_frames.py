"""Paired real-frame FP32 diagnostic. Not a queued stream or device acceptance."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--calibration-zip', type=Path, required=True)
    p.add_argument('--frames', default='000005_10,000000_10,000058_10')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmups', type=int, default=4)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--comparison', choices=('right-trim', 'host-postprocess', 'adaptations', 'mask-grouped', 'backend', 'byte-transfer', 'trt-stream', 'front-metadata', 'combined-input'), default='right-trim')
    p.add_argument('--trt-root',type=Path)
    p.add_argument('--precision',choices=('fp32','fp16'),default='fp32')
    args = p.parse_args()
    if args.comparison in ('backend','trt-stream') and args.trt_root is None:p.error('--trt-root required for backend comparison')
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output, snapshot, compare_snapshots
    out = checked_output(ROOT, args.output_dir)
    if args.rounds < 2 or args.warmups < 1:
        raise ValueError('at least two rounds and one warmup required')
    out.mkdir(parents=True, exist_ok=False)
    for key in ('YOLO_CONFIG_DIR', 'MPLCONFIGDIR', 'TORCH_HOME', 'HF_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH'):
        os.environ[key] = str(out / 'cache' / key)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    import numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
    from lightbackbone_stereo_yolo.foreground.speed_candidates import TrimmedStereoEncoder, HostPostprocessFrontend
    from lightbackbone_stereo_yolo.foreground.speed_stream import stats
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame, ImageGeometry, RectifiedCalibration
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    assets = ROOT / 'outputs/local-speed-20261204/assets'
    routes = {}
    labels = ('baseline', 'right_trim') if args.comparison == 'right-trim' else ('right_trim', 'trim_host')
    if args.comparison=='adaptations': labels=('baseline','control','lite')
    if args.comparison=='mask-grouped': labels=('mask_baseline','mask_grouped')
    if args.comparison=='backend': labels=('pytorch','fp32','fp16')
    if args.comparison=='byte-transfer': labels=('transfer_baseline','byte_lookup')
    if args.comparison=='trt-stream': labels=('default_stream','serial_stream')
    if args.comparison=='front-metadata': labels=('metadata_baseline','metadata_cpu')
    if args.comparison=='combined-input': labels=('combined_baseline','combined_input')
    for label in labels:
        route = RouteB.from_weights(assets / 'yolo26n-seg.pt', assets / 'best_r2.pt', device, assets / 'endpoint-2000.pt')
        route.stereo_right_only = True
        route.mask_sampler = sample_candidate_masks
        if label=='mask_grouped':
            from lightbackbone_stereo_yolo.foreground.speed_masks import sample_grouped_masks
            route.mask_sampler=sample_grouped_masks
        if args.comparison=='adaptations' and label!='baseline':
            from lightbackbone_stereo_yolo.foreground.speed_loading import load_adaptation
            load_adaptation(route,ROOT/('outputs/local-speed-20261204/neck-'+label+'-001/checkpoint-006000.pt'))
        if label in ('byte_lookup','combined_input'):
            from lightbackbone_stereo_yolo.foreground.speed_transfer import LookupStereoPreparation
            route.stereo_input_preparer=LookupStereoPreparation(route.normalization,device)
        if label == 'trim_host' or args.comparison in ('adaptations','mask-grouped','backend','byte-transfer','trt-stream','front-metadata','combined-input'):
            route.frontend = HostPostprocessFrontend(route.frontend)
        if label in ('metadata_cpu','combined_input'):
            from lightbackbone_stereo_yolo.foreground.speed_front_metadata import MetadataFrontend
            route.frontend=MetadataFrontend(route.frontend)
        if label != 'baseline' or args.comparison=='adaptations':
            route.encoder = TrimmedStereoEncoder(route.frontend, route.encoder.neck).eval()
        if args.comparison=='backend' and label!='pytorch':
            from lightbackbone_stereo_yolo.foreground import speed_trt
            route.trt_calls=speed_trt.configure(route,args.trt_root/label,(384,1248),label,True,True)
        if args.comparison=='trt-stream':
            from lightbackbone_stereo_yolo.foreground import speed_trt
            route.trt_calls=speed_trt.configure(route,args.trt_root/args.precision,(384,1248),args.precision,True,True)
            if label=='serial_stream':
                from lightbackbone_stereo_yolo.foreground.speed_serial_stream import use_serial_cuda_stream
                use_serial_cuda_stream(route)
        routes[label] = route
    frames, source = [], []
    with ZipFile(args.calibration_zip) as archive:
        for frame_id in args.frames.split(','):
            paths = [args.dataset / 'training' / view / (frame_id + '.png') for view in ('image_2', 'image_3')]
            rgb = [torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).permute(2, 0, 1) for path in paths]
            hw = tuple(rgb[0].shape[-2:])
            cal = _rectified_calibration(archive, frame_id)
            frames.append(StereoFrame(frame_id, *rgb, RectifiedCalibration(cal['bf_px_m'], cal['cx_delta_px']),
                perf_counter(), ImageGeometry(hw, hw, (1., 1.), (0., 0.))))
            source.append(dict(frame_id=frame_id, native_hw=hw,
                image_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]))
    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    observations, saved, comparisons = [], [], []
    with torch.inference_mode():
        for frame in frames:
            print('warming', frame.frame_id, flush=True)
            for _ in range(args.warmups):
                for route in routes.values():
                    result = route.run(frame, budget_s=.150)
                    if result.frame_status == 'failed':
                        raise RuntimeError(result.frame_failure_reason)
            for index in range(args.rounds):
                pair = {}
                order = labels if index % 2 == 0 else labels[::-1]
                for label in order:
                    route = routes[label]
                    synchronize()
                    start = perf_counter()
                    result = route.run(frame, budget_s=.150)
                    synchronize()
                    wall_ms = (perf_counter() - start) * 1000
                    trace = snapshot(route.last_trace)
                    snap = snapshot(result)
                    pair[label] = dict(result=snap, trace={k: v for k, v in trace.items() if k != 'stages_ms'})
                    saved.append(dict(frame_id=frame.frame_id, round=index, variant=label, **pair[label]))
                    observations.append(dict(frame_id=frame.frame_id, round=index, variant=label, wall_ms=wall_ms,
                        frame_status=result.frame_status, delivered=len(result.instance_ids), failed=len(result.failed_instance_ids),
                        windows=len(trace.get('window_owner_candidate_indices', [])),
                        stages_ms_async_diagnostic_only=trace.get('stages_ms', {})))
                comparisons.append(dict(frame_id=frame.frame_id, round=index, **compare_snapshots(pair[labels[0]], pair[labels[1]])))
            print('measured', frame.frame_id, flush=True)
    # Never serialize or compare tensors inside the measured service interval.
    torch.save(saved, out / 'all-output-snapshots.pt')
    summary = []
    for frame in frames:
        for label in routes:
            rows = [r for r in observations if r['frame_id'] == frame.frame_id and r['variant'] == label]
            summary.append(dict(frame_id=frame.frame_id, variant=label, wall_ms=stats([r['wall_ms'] for r in rows])))
    report = dict(kind='paired-predecoded-CPU-input-to-CPU-output-service-diagnostic',
        includes_image_decode=False, includes_queue=False, precision='PyTorch FP32; TF32 off',
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        sources=source, warmups=args.warmups, rounds=args.rounds, weights=routes[labels[0]].weights_hashes,
        comparison=args.comparison, variants=labels,variant_weights={k:dict(v.weights_hashes) for k,v in routes.items()},
        same_exact_controls=['stereo_right_only', 'sample_candidate_masks'],
        summary=summary, observations=observations, comparisons=comparisons,
        all_pairs_exact=all(c['exact'] for c in comparisons),
        quality_acceptance=False, orin_latency_acceptance=False, full_stream_acceptance=False)
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(summary=summary, all_pairs_exact=report['all_pairs_exact'])), flush=True)


if __name__ == '__main__':
    main()






