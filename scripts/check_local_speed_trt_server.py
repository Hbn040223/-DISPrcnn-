"""Isolated server TensorRT FP32/FP16, profile and builder single-variable checks."""
import argparse,json,os,sys,shutil,subprocess,hashlib
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output
    out=checked_output(ROOT,a.output);out.mkdir(parents=True,exist_ok=False)
    for k in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','XDG_CACHE_HOME'):os.environ[k]=str(out/'cache'/k)
    import torch,tensorrt as trt
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground import speed_trt as backend
    from lightbackbone_stereo_yolo.foreground.speed_bank import select_bank
    from lightbackbone_stereo_yolo.foreground.speed_stream import stats
    from lightbackbone_stereo_yolo.foreground.preflight import source_manifest
    torch.set_num_threads(2);torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    run=ROOT/'outputs/local-speed-20261204';assets=run/'assets';device=torch.device('cuda:0')
    route=RouteB.from_weights(assets/'yolo26n-seg.pt',assets/'best_r2.pt',device,assets/'endpoint-2000.pt')
    protocol=dict(source=source_manifest(ROOT),weights=dict(route.weights_hashes),torch=torch.__version__,cuda=torch.version.cuda,
        tensorrt=trt.__version__,gpu=torch.cuda.get_device_name(),orin_acceptance=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    graphs=out/'graphs';specs=backend.export_graphs(route,graphs,(384,1248))
    bank=torch.load(run/'real-bank-001/000005_10.pt',map_location='cpu',weights_only=True)
    reference=backend.IDispGraph(route.idisp).eval();reports=[]
    for precision,opt,level in [('fp32',8,0),('fp16',8,0),('fp32',18,0),('fp32',8,3)]:
        label=precision if opt==8 and level==0 else f'{precision}-opt{opt}-level{level}'
        directory=out/label;directory.mkdir(exist_ok=False)
        backend.BUILD_OPT=opt;backend.BUILD_LEVEL=level
        names=('left','stereo','idisp') if label in ('fp32','fp16') else ('idisp',)
        for name in names:
            shutil.copyfile(graphs/(name+'.onnx'),directory/(name+'.onnx'))
            backend.build_engine(directory,name,specs[name],precision)
            manifest=directory/f'{name}-{precision}-manifest.json'
            metadata=json.loads(manifest.read_text());metadata['provenance']=protocol
            metadata['cache_key']=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
            manifest.write_text(json.dumps(metadata,indent=2)+'\n')
        engine=backend.Plan(directory/f'idisp-{precision}.plan',('residual','valid','peak','entropy'))
        report=dict(label=label,precision=precision,opt_batch=opt,builder_level=level,profile_id=0,windows={})
        with torch.inference_mode():
            for count in (1,3,5,10,18):
                x,crop,valid,right_valid=select_bank(bank,count,device)
                inputs=dict(left=x[0],right=x[1],p3=x[2],p4=x[3],left_valid=valid,right_valid=right_valid)
                expected=reference(*x,valid,right_valid)
                samples=[];pytorch_samples=[]
                for iteration in range(-4,24):
                    torch.cuda.synchronize();start=perf_counter();result=engine(**inputs)
                    cpu=[v.cpu() for v in result];torch.cuda.synchronize();elapsed=(perf_counter()-start)*1000
                    if iteration>=0:samples.append(elapsed)
                    torch.cuda.synchronize();ptstart=perf_counter();pt=reference(*x,valid,right_valid)
                    ptcpu=[v.cpu() for v in pt];torch.cuda.synchronize()
                    if iteration>=0:pytorch_samples.append((perf_counter()-ptstart)*1000)
                differences=[]
                for left,right in zip(expected,result):
                    differences.append(dict(dtype=str(right.dtype),shape=list(right.shape),exact=bool(torch.equal(left,right)),
                        max_abs=float((left.float()-right.float()).abs().max())))
                report['windows'][str(count)]=dict(actual_batch=count,profile_id=0,wall_all_outputs_D2H=stats(samples),pytorch_same_outputs_D2H=stats(pytorch_samples),samples_ms=samples,pytorch_samples_ms=pytorch_samples,differences=differences)
            # Shapes24/25 are explicit synthetic integrity diagnostics, not real load benchmarks.
            from collections import Counter
            from lightbackbone_stereo_yolo.local_aggregation import AttentionPyramid
            from lightbackbone_stereo_yolo.roi import CropMetadata
            integrity=[]
            for count in (0,24,25,49):
                features=[torch.randn(count,96,h,h,device=device) for h in (56,56,28,14)]
                valid=torch.ones(count,1,56,56,dtype=torch.bool,device=device);unit=torch.ones(count,device=device)
                crop=CropMetadata(unit,unit,unit*56,unit,unit*56,unit*56,unit*56,fixed_size=56)
                calls=Counter();head=backend.TensorRTIDisp(engine,calls)
                prediction=head(features[0],features[1],AttentionPyramid(features[0],features[2],features[3]),crop,valid,right_spatial_valid=valid)
                torch.cuda.synchronize()
                integrity.append(dict(synthetic=True,count=count,output_count=len(prediction.residual),engine_enqueues=calls['idisp']))
                if len(prediction.residual)!=count:raise RuntimeError('chunk output count differs')
            report['synthetic_integrity']=integrity
        (directory/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        reports.append(report);print('TRT-COMPLETE',label,flush=True)
    (out/'result.json').write_text(json.dumps(dict(reports=reports,complete=True,quality_accepted=False),indent=2)+'\n')
    import runpy
    sys.argv=['benchmark_local_speed_frames.py','--dataset','/home/huangbining/datasets/KITTI2015','--calibration-zip','/home/huangbining/datasets/KITTI2015/data_scene_flow_calib.zip',
        '--comparison','backend','--trt-root',str(out),'--rounds','24','--output-dir',str(out/'full-frame-paired')]
    runpy.run_path(str(ROOT/'scripts/benchmark_local_speed_frames.py'),run_name='__main__')
    sys.argv=['evaluate_local_speed_trt.py','--manifest','/home/huangbining/reproduce/foreground-stereo-route-b-20261203/outputs/foreground-stereo-route-b-20261203/data-002/manifest.json',
        '--trt-root',str(out),'--output',str(out/'automatic-quality')]
    runpy.run_path(str(ROOT/'scripts/evaluate_local_speed_trt.py'),run_name='__main__')
    rows=json.loads(Path('/home/huangbining/reproduce/foreground-stereo-route-b-20261203/outputs/foreground-stereo-route-b-20261203/data-002/manifest.json').read_text())
    ids=','.join(r['frame_id'] for r in rows if r['role']=='selection')
    sys.argv=['benchmark_local_speed_frames.py','--dataset','/home/huangbining/datasets/KITTI2015','--calibration-zip','/home/huangbining/datasets/KITTI2015/data_scene_flow_calib.zip',
        '--comparison','byte-transfer','--frames',ids,'--rounds','12','--output-dir',str(out/'byte-transfer-paired')]
    runpy.run_path(str(ROOT/'scripts/benchmark_local_speed_frames.py'),run_name='__main__')

if __name__=='__main__':main()



