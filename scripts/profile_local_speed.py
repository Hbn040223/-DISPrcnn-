"""P0 trained iDisp operator diagnostic. Synthetic features are NOT real RoI evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--windows',default='1,3,5,10,18')
    p.add_argument('--rounds',type=int,default=12)
    p.add_argument('--warmups',type=int,default=4)
    p.add_argument('--profile',action='store_true')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--synthetic-diagnostic',action='store_true')
    inputs.add_argument('--bank',type=Path)
    args=p.parse_args()
    counts=[int(x) for x in args.windows.split(',')]
    if min(counts)<1 or args.rounds<1 or args.warmups<1: p.error('positive counts required')
    out=args.output_dir.resolve()
    if (ROOT/'outputs/local-speed-20261204').resolve() not in out.parents:
        p.error('output must stay inside task namespace')
    out.mkdir(parents=True,exist_ok=False)
    for key in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH'):
        os.environ[key]=str(out/'cache'/key)
    os.environ['YOLO_AUTOINSTALL']='false'
    import torch
    from lightbackbone_stereo_yolo.local_disparity import RegularizedIDispHead
    from lightbackbone_stereo_yolo.local_aggregation import AttentionPyramid
    from lightbackbone_stereo_yolo.roi import CropMetadata
    from lightbackbone_stereo_yolo.foreground.speed_stream import stats
    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no CPU substitution')
    checkpoint=ROOT/'outputs/local-speed-20261204/assets/endpoint-2000.pt'
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest!='813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f':
        raise ValueError('B1 hash differs')
    head=RegularizedIDispHead(96,16,cost_backend='bmm').to(device).eval()
    head.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['idisp'],strict=True)
    head.force_fp32_aggregation=True
    bank=torch.load(args.bank,map_location='cpu',weights_only=True) if args.bank else None
    def state():
        try: return subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu,clocks.sm','--format=csv,noheader'],text=True)
        except (OSError,subprocess.CalledProcessError): return None
    report=dict(input_kind='synthetic random features; no GT or real-window claim',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else 'see-transfer-manifest',
        device=str(device),torch=torch.__version__,cuda=torch.version.cuda,weights_sha256=digest,
        precision='fp32, TF32 off, force_fp32_aggregation=True',gpu_before=state(),
        quality_acceptance=False,orin_latency_acceptance=False,full_frame_benchmark=False,
        warmups=args.warmups,rounds=args.rounds,windows={})
    if bank is not None:
        report.update(input_kind='real RoI bank prefixes; operator diagnostic, not full-frame acceptance',
            bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(),bank_provenance=bank['provenance'])
    for count in counts:
        if bank is not None:
            from lightbackbone_stereo_yolo.foreground.speed_bank import select_bank
            x,crop,valid,right_valid=select_bank(bank,count,device)
        else:
            x=[torch.randn(count,96,h,w,device=device) for h,w in ((56,56),(56,56),(28,28),(14,14))]
            valid=torch.ones(count,1,56,56,device=device,dtype=torch.bool)
            right_valid=valid
            unit=torch.ones(count,device=device)
            crop=CropMetadata(unit,unit,unit*56,unit,unit*56,unit*56,unit*56,fixed_size=56)
        def forward(): return head(x[0],x[1],AttentionPyramid(x[0],x[2],x[3]),crop,valid,right_spatial_valid=right_valid)
        wall,gpu=[],[]
        with torch.inference_mode():
            for iteration in range(-args.warmups,args.rounds):
                if device.type=='cuda':
                    torch.cuda.synchronize(device)
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start=perf_counter()
                if device.type=='cuda': begin.record()
                result=forward()
                if device.type=='cuda': end.record()
                cpu=result.absolute.cpu()
                if device.type=='cuda': torch.cuda.synchronize(device)
                elapsed=(perf_counter()-start)*1000
                if not torch.isfinite(cpu).all(): raise RuntimeError('nonfinite output')
                if iteration>=0:
                    wall.append(elapsed)
                    if device.type=='cuda': gpu.append(begin.elapsed_time(end))
            if args.profile and count in (1,18):
                activities=[torch.profiler.ProfilerActivity.CPU]
                if device.type=='cuda': activities.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=activities,record_shapes=True) as prof:
                    forward()
                    if device.type=='cuda': torch.cuda.synchronize(device)
                prof.export_chrome_trace(str(out/f'operators-W{count}.json'))
                (out/f'operators-W{count}.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total' if device.type=='cuda' else 'self_cpu_time_total',row_limit=50),encoding='utf-8')
        report['windows'][str(count)]=dict(actual_batch=count,shape=list(x[0].shape),
            wall_including_absolute_D2H=stats(wall),gpu_head=stats(gpu),wall_samples_ms=wall,gpu_samples_ms=gpu,
            backend='pytorch',profile_id=None,extra_valid_peak_D2H_included=False)
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(count,report['windows'][str(count)]['wall_including_absolute_D2H'],flush=True)
    report['gpu_after']=state()
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__': main()
