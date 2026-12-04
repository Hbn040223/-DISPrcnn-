"""Balanced real-window head timing; not whole-frame or board acceptance."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def balanced_orders(names, rounds):
    names = tuple(names)
    if not names or len(set(names)) != len(names) or rounds < 1 or rounds % len(names):
        raise ValueError('unique names and a positive multiple of their count required')
    return [names[i % len(names):] + names[:i % len(names)] for i in range(rounds)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from collections import Counter
    import hashlib
    import subprocess
    import torch
    from lightbackbone_stereo_yolo.local_disparity import RegularizedIDispHead
    from lightbackbone_stereo_yolo.local_aggregation import AttentionPyramid
    from lightbackbone_stereo_yolo.foreground import speed_trt as backend
    from lightbackbone_stereo_yolo.foreground.speed_bank import select_bank
    from lightbackbone_stereo_yolo.foreground.speed_stream import stats
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output
    out = checked_output(ROOT, a.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run = ROOT / 'outputs/local-speed-20261204'
    weight = run / 'assets/endpoint-2000.pt'
    if hashlib.sha256(weight.read_bytes()).hexdigest() != '813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f':
        raise ValueError('B1 hash mismatch')
    state = torch.load(weight, map_location='cpu', weights_only=False)
    pt = RegularizedIDispHead(96, 16, cost_backend='bmm').cuda().eval()
    pt.force_fp32_aggregation = True
    pt.load_state_dict(state['idisp'], strict=True)
    heads = {'pt': pt}
    plans = {}
    for label in ('fp32', 'fp16', 'fp32-opt18-level0', 'fp32-opt8-level3'):
        precision = 'fp16' if label == 'fp16' else 'fp32'
        plan = backend.Plan(run / 'server-trt-001' / label / ('idisp-' + precision + '.plan'), ('residual', 'valid', 'peak', 'entropy'))
        plans[label] = plan
        heads[label] = backend.TensorRTIDisp(plan, Counter()).cuda().eval()
    bank = torch.load(run / 'real-bank-001/000005_10.pt', map_location='cpu', weights_only=True)
    orders = balanced_orders(heads, 25)
    def gpu():
        return subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,clocks.sm,temperature.gpu,power.draw,power.limit','--format=csv,noheader'],text=True)
    report = dict(kind='balanced-head-only', orin_acceptance=False, orders=orders, windows={}, gpu_before=gpu(), torch=torch.__version__, cuda=torch.version.cuda, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    with torch.inference_mode():
        for count in (1, 3, 5, 10, 18):
            x, crop, valid, right_valid = select_bank(bank, count, 'cuda:0')
            attention = AttentionPyramid(x[0], x[2], x[3])
            def invoke(name):
                result = heads[name](x[0], x[1], attention, crop, valid, right_spatial_valid=right_valid)
                return [getattr(result, key).cpu() for key in ('absolute', 'valid', 'peak', 'entropy')]
            for name in heads:
                for _ in range(4):
                    invoke(name)
            expected = invoke('pt')
            samples = {name: [] for name in heads}
            differences = {}
            for order in orders:
                for name in order:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    result = invoke(name)
                    torch.cuda.synchronize()
                    samples[name].append((perf_counter() - start) * 1000)
                    differences[name] = [dict(exact=bool(torch.equal(l, r)), max_abs=float((l.float()-r.float()).abs().max())) for l, r in zip(expected, result)]
            report['windows'][str(count)] = dict(actual_batch=count, samples_ms=samples, timings={k:stats(v) for k,v in samples.items()}, differences=differences,
                profiles={k:int(v.context.active_optimization_profile) for k,v in plans.items()},input_shapes={k:{name:list(plan.context.get_tensor_shape(name)) for name in plan.inputs} for k,plan in plans.items()})
            (out / 'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print('BALANCED-COMPLETE', count, flush=True)
    report['complete'] = True
    report['gpu_after'] = gpu()
    (out / 'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
