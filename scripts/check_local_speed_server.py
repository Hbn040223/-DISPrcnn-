"""Server component and queued diagnostic; never an Orin acceptance result."""
import argparse,json,os,sys,subprocess
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--variants',default='baseline,control,lite');p.add_argument('--byte-preparation',action='store_true');p.add_argument('--cpu-metadata',action='store_true');a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output
    out=checked_output(ROOT,a.output);out.mkdir(parents=True,exist_ok=False)
    for k in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','XDG_CACHE_HOME'):os.environ[k]=str(out/'cache'/k)
    import torch,numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.speed_candidates import TrimmedStereoEncoder,HostPostprocessFrontend
    from lightbackbone_stereo_yolo.foreground.speed_loading import load_adaptation
    from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.speed_stream import run_replay,summarize_cohort
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    run=ROOT/'outputs/local-speed-20261204';assets=run/'assets';device=torch.device('cuda:0')
    frames=[]
    dataset=Path('/home/huangbining/datasets/KITTI2015')
    with ZipFile(dataset/'data_scene_flow_calib.zip') as archive:
        for fid in ('000005_10','000000_10','000058_10'):
            rgb=[torch.from_numpy(np.array(Image.open(dataset/'training'/side/(fid+'.png')).convert('RGB'))).permute(2,0,1) for side in ('image_2','image_3')]
            cal=_rectified_calibration(archive,fid);hw=tuple(rgb[0].shape[-2:])
            frames.append(StereoFrame(fid,*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.))))
    rows=json.loads(Path('/home/huangbining/reproduce/foreground-stereo-route-b-20261203/outputs/foreground-stereo-route-b-20261203/data-002/manifest.json').read_text())
    mixed=[]
    with ZipFile(dataset/'data_scene_flow_calib.zip') as archive:
        for row in rows:
            if row['role']!='selection':continue
            fid=row['frame_id']
            rgb=[torch.from_numpy(np.array(Image.open(row['paths'][side]).convert('RGB'))).permute(2,0,1) for side in ('left','right')]
            hw=tuple(rgb[0].shape[-2:]);cal=_rectified_calibration(archive,fid)
            mixed.append(StereoFrame(fid,*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.))))
    ledger=torch.load(run/'automatic-evaluation-001/baseline-outputs.pt',map_location='cpu',weights_only=True)
    heavy_ids={r['frame_id'] for r in ledger if len(r['trace'].get('window_owner_candidate_indices',[]))>=18}
    heavy=[f for f in mixed if f.frame_id in heavy_ids]
    modes=[('mixed-internal32',mixed),('single-heavy-source-steady-diagnostic',[frames[0]])]
    if len(heavy)>=3:modes.append(('diverse-natural-at-least18',heavy))
    (out/'frozen-sequences.json').write_text(json.dumps({name:[sources[i%len(sources)].frame_id for i in range(600)] for name,sources in modes},indent=2)+'\n')
    def gpu():
        return subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,clocks.sm','--format=csv,noheader'],text=True)
    # Mutually exclusive synchronized host intervals, separate from normal timing.
    def attribution(route,frame):
        import lightbackbone_stereo_yolo.foreground.local_pipeline as pipeline
        import lightbackbone_stereo_yolo.foreground.rgb_transfer as transfer
        timers={};restorations=[]
        def wrap(obj,name,label):
            original=getattr(obj,name)
            def timed(*args,**kwargs):
                torch.cuda.synchronize();start=perf_counter()
                value=original(*args,**kwargs)
                torch.cuda.synchronize();timers[label]=timers.get(label,0)+(perf_counter()-start)*1000
                return value
            setattr(obj,name,timed);restorations.append((obj,name,original))
        original_front=route.frontend
        class Front:
            def __getattr__(self,name):return getattr(original_front,name)
            def __call__(self,*args,**kwargs):
                torch.cuda.synchronize();start=perf_counter();value=original_front(*args,**kwargs)
                torch.cuda.synchronize();timers['input_left_frontend']=(perf_counter()-start)*1000;return value
        try:
            route.frontend=Front()
            prep_object=route if hasattr(route,'stereo_input_preparer') else transfer
            prep_name='stereo_input_preparer' if hasattr(route,'stereo_input_preparer') else 'prepare_stereo_inputs'
            for obj,name,label in ((route.encoder,'forward','right_backbone_neck'),(route.idisp,'forward','idisp'),
                (route,'mask_sampler','mask_coarse_roi'),(pipeline,'build_coarse_evidence','mask_coarse_roi'),
                (pipeline,'sample_roi_feature','mask_coarse_roi'),(prep_object,prep_name,'right_input_prepare')):
                wrap(obj,name,label)
            torch.cuda.synchronize();start=perf_counter();result=route.run(frame,budget_s=.150);torch.cuda.synchronize()
            total=(perf_counter()-start)*1000
            return dict(service_ms=total,buckets=timers,selection_delivery_unexplained_ms=total-sum(timers.values()),
                frame_status=result.frame_status,synchronization_instrumentation=True,not_normal_latency=True)
        finally:
            route.frontend=original_front
            for obj,name,original in reversed(restorations):setattr(obj,name,original)
    reports=[]
    variants=a.variants.split(',')
    if any(v not in ('baseline','control','lite') for v in variants):raise ValueError('unknown variant')
    for variant in variants:
        route=RouteB.from_weights(assets/'yolo26n-seg.pt',assets/'best_r2.pt',device,assets/'endpoint-2000.pt')
        if variant!='baseline':load_adaptation(route,run/('neck-'+variant+'-001/checkpoint-006000.pt'))
        route.frontend=HostPostprocessFrontend(route.frontend)
        if a.cpu_metadata:
            from lightbackbone_stereo_yolo.foreground.speed_front_metadata import MetadataFrontend
            route.frontend=MetadataFrontend(route.frontend)
        route.encoder=TrimmedStereoEncoder(route.frontend,route.encoder.neck).eval()
        route.stereo_right_only=True;route.mask_sampler=sample_candidate_masks;route.skip_empty_stereo=True
        if a.byte_preparation:
            from lightbackbone_stereo_yolo.foreground.speed_transfer import LookupStereoPreparation
            route.stereo_input_preparer=LookupStereoPreparation(route.normalization,device)
        if variant=='baseline' and len(heavy)<3:
            discovered=[]
            for row in rows:
                if row['role']!='train':continue
                rgb=[torch.from_numpy(np.array(Image.open(row['paths'][side]).convert('RGB'))).permute(2,0,1) for side in ('left','right')]
                hw=tuple(rgb[0].shape[-2:]);cal=row['calibration']
                frame=StereoFrame(row['frame_id'],*rgb,RectifiedCalibration(cal['fb'],cal['cx_offset']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
                result=route.run(frame)
                count=len(route.last_trace.get('window_owner_candidate_indices',[]))
                discovered.append(dict(frame_id=frame.frame_id,windows=count,frame_status=result.frame_status))
                if result.frame_status=='complete' and count>=18:heavy.append(frame)
                if len(heavy)>=3:break
            (out/'heavy-source-discovery.json').write_text(json.dumps(dict(role='train RGB for timing load only; no GT quality selection',records=discovered,selected=[f.frame_id for f in heavy]),indent=2)+'\n')
            if len(heavy)>=3:modes.append(('diverse-natural-at-least18',heavy))
            (out/'frozen-sequences.json').write_text(json.dumps({name:[sources[i%len(sources)].frame_id for i in range(600)] for name,sources in modes},indent=2)+'\n')
        for frame in frames:
            for _ in range(4):
                result=route.run(frame)
                if result.frame_status!='complete':raise RuntimeError(result.frame_failure_reason)
        profile=[dict(frame_id=frame.frame_id,**attribution(route,frame)) for frame in frames]
        (out/(variant+'-attribution.json')).write_text(json.dumps(profile,indent=2)+'\n')
        for mode,sources in modes:
            windows=[];service_start_gpu=gpu();delivered_results=[];sequence=[0]
            items=[sources[i%len(sources)] for i in range(600)]
            def callback(frame):
                i=sequence[0];sequence[0]+=1
                result=route.run(frame,budget_s=.150)
                delivered_results.append(dict(seq=i,result=result,trace=route.last_trace))
                windows.append(len(route.last_trace.get('window_owner_candidate_indices',[])))
                if len(windows)%100==0:print('STREAM-PROGRESS',variant,mode,len(windows),flush=True)
                if result.frame_status!='complete':raise RuntimeError(result.frame_failure_reason)
                return result
            records,arrivals,cutoff=run_replay(items,callback,rate_hz=5.)
            report=summarize_cohort(records,arrivals,cutoff)
            report.update(rows=records,arrivals=arrivals,cutoff_s=cutoff)
            from lightbackbone_stereo_yolo.foreground.speed_frame_probe import snapshot
            torch.save(snapshot(delivered_results),out/(variant+'-'+mode+'-outputs.pt'))
            del delivered_results
            report.update(cpu_metadata=a.cpu_metadata,byte_preparation=a.byte_preparation,full_cpu_outputs_retained=True,variant=variant,mode=mode,actual_window_counts=windows,gpu_before=service_start_gpu,gpu_after=gpu(),
                source_frames=[f.frame_id for f in sources],actual_all_at_least18=all(w>=18 for w in windows),actual_all_exactly18=all(w==18 for w in windows),
                orin_acceptance=False,real_diverse_heavy_acceptance=False,weights=dict(route.weights_hashes))
            (out/(variant+'-'+mode+'.json')).write_text(json.dumps(report,indent=2)+'\n')
            reports.append(dict(variant=variant,mode=mode,report_file=variant+'-'+mode+'.json'))
            print('STREAM-DONE',variant,mode,flush=True)
        del route;torch.cuda.empty_cache()
    (out/'result.json').write_text(json.dumps(dict(complete=True,reports=reports,orin_acceptance=False),indent=2)+'\n')

if __name__=='__main__':main()






