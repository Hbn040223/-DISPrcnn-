"""Same-session A-control/B1/full-stereo experiment in fresh B-owned output."""
from pathlib import Path
import argparse,json,os,sys,subprocess
from dataclasses import fields
from time import perf_counter
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def save_result(out,frame,result,trace,service,candidates=None):
    import numpy as np
    ignored={'disparity_raw_px','foreground_valid','confidence','roi_geometry'}
    record={f.name:getattr(result,f.name) for f in fields(result) if f.name not in ignored}
    record.update(frame_status=result.frame_status,deadline_status=result.deadline_status,service_ms=service,trace=trace)
    extras={}
    if candidates is not None:
        extras['mask_extents']=np.array([m.extent_input_xyxy if m is not None else (0,0,0,0) for m in candidates.masks],dtype=np.int64).reshape(-1,4)
        for i,mask in enumerate(candidates.masks):
            extras['frontend_mask_'+str(i)]=mask.values.cpu().numpy() if mask is not None else np.empty((0,0),dtype=bool)
        if candidates.masks and candidates.masks[0] is not None:
            record['frontend_mask_geometry']={f.name:getattr(candidates.masks[0].image_geometry,f.name) for f in fields(candidates.masks[0].image_geometry)}
    np.savez_compressed(out/(frame.frame_id+'.npz'),disparity_raw_px=result.disparity_raw_px.numpy(),
        foreground_valid=result.foreground_valid.numpy(),confidence=result.confidence.numpy() if result.confidence is not None else np.empty(0),
        roi_windows=result.roi_geometry.windows.numpy(),instance_ids=np.array(result.instance_ids),**extras)
    (out/(frame.frame_id+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','frontend-weights','reference-weights','candidate','source','full-weights','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cohort',choices=('historical40','internal32'),default='historical40')
    p.add_argument('--arms',default='A,B,FULL')
    p.add_argument('--calibration-zip',type=Path)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--profile-arm',default='B')
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output
    out=checked_b_output(ROOT,a.output);out.mkdir(parents=True,exist_ok=False)
    for variable,folder in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),('HF_HOME','hf'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton')]:
        os.environ[variable]=str(out/'cache'/folder)
    os.environ['YOLO_AUTOINSTALL']='false'
    import numpy as np
    import torch
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.reference_a_control import RouteA,OfficialFrontend
    from lightbackbone_stereo_yolo.foreground.dense_control import DenseControl
    from lightbackbone_stereo_yolo.foreground.preflight import source_manifest,file_sha256
    from lightbackbone_stereo_yolo.foreground.probes import ModuleIntervals
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2);torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    if a.cohort=='historical40':
        rows=[json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
        rows=[r for r in rows if r['dataset']=='KITTI_Stereo2015']
        assert len(rows)==40
        with ZipFile(a.calibration_zip) as archive:
            for row in rows:
                cal=_rectified_calibration(archive,row['canonical_frame_id'])
                row.update(frame_id=row['canonical_frame_id'],paths={s:row[s] for s in ('left','right')},
                    cal=RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']))
    else:
        rows=[r for r in json.loads(a.manifest.read_text()) if r['role']=='selection']
        assert len(rows)==32
        for row in rows:row['cal']=RectifiedCalibration(row['calibration']['fb'],row['calibration']['cx_offset'])
    decoded=[(r,[torch.from_numpy(np.array(Image.open(r['paths'][s]).convert('RGB'))).permute(2,0,1) for s in ('left','right')]) for r in rows]
    arms={}
    class Recorder:
        def __init__(self,frontend):self.frontend=frontend;self.last=None;self.weights_sha256=frontend.weights_sha256
        def __call__(self,frame):self.last=self.frontend(frame);return self.last
    for name in a.arms.split(','):
        if name=='A':arms[name]=RouteA.from_checkpoint(a.reference_weights,a.source,device,frontend=OfficialFrontend(a.frontend_weights,device))
        elif name in ('B','B_META','B_META_RIGHT'):
            arms[name]=RouteB.from_weights(a.frontend_weights,a.reference_weights,device,a.candidate)
            if name in ('B_META','B_META_RIGHT'):
                from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
                arms[name].mask_sampler=sample_candidate_masks
            if name=='B_META_RIGHT':arms[name].stereo_right_only=True
        elif name in ('FULL','FULL_SF'):arms[name]=DenseControl(OfficialFrontend(a.frontend_weights,device),a.source,a.full_weights,device)
        else:raise ValueError('unknown arm')
        arms[name].frontend=Recorder(arms[name].frontend)
        (out/name).mkdir()
    protocol=dict(source=source_manifest(ROOT),cohort=a.cohort,arms=list(arms),shared_gpu=True,precision='fp32',
        tf32=False,top_crop_px=0,full_max_disparity=192,far_rejection=False,optimizer_created=False,
        frontier='predecoded RGB through CPU foreground disparity delivery; excludes file persistence',
        frames=[r['frame_id'] for r,_ in decoded],frontend_sha256=file_sha256(a.frontend_weights),
        candidate_sha256=file_sha256(a.candidate),full_weights_sha256=file_sha256(a.full_weights),
        original_A_writes=False,original_A_source='23d84d4 route_a.py exact source copy, B-only comparison arm',
        gpu_before=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm','--format=csv,noheader'],text=True))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in arms:(out/name/'protocol.json').write_text(json.dumps({**protocol,'arm':name},indent=2)+'\n')
    def frame(item):
        row,images=item;hw=tuple(images[0].shape[-2:])
        return StereoFrame(row['frame_id'],*images,row['cal'],perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
    for route in arms.values():
        for _ in range(2):
            result=route.run(frame(decoded[0]));assert result.frame_status=='complete',result.frame_failure_reason
    results={name:[] for name in arms}
    names=list(arms)
    for index,item in enumerate(decoded):
        order=names[index%len(names):]+names[:index%len(names)]
        for name in order:
            route=arms[name]
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            f=frame(item);start=f.arrival_time_s
            result=route.run(f)
            torch.cuda.synchronize();service=(perf_counter()-start)*1000
            record=save_result(out/name,f,result,route.last_trace,service,route.frontend.last)
            record['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            results[name].append(record)
            print('CONTROL',index,name,f.frame_id,result.frame_status,len(result.instance_ids),round(service,2),flush=True)
            if result.frame_status!='complete':raise RuntimeError(result.frame_failure_reason)
    for name,records in results.items():
        times=[r['service_ms'] for r in records]
        summary=dict(frames=len(records),service_p50_ms=float(np.percentile(times,50)),service_p95_ms=float(np.percentile(times,95)),
            complete=sum(r['frame_status']=='complete' for r in records),known=sum(len(r['known_instance_ids']) for r in records),
            delivered=sum(len(r['instance_ids']) for r in records),local_windows=sum(len(r['trace'].get('window_owner_candidate_indices',[])) for r in records),
            peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),rows=records,shared_gpu=True)
        (out/name/'run.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if a.profile and a.profile_arm in arms:
        loads=sorted(results[a.profile_arm],key=lambda r:len(r['trace']['window_owner_candidate_indices']))
        ids=list(dict.fromkeys(loads[i]['frame_id'] for i in (0,len(loads)//2,-1)))
        route=arms[a.profile_arm];interval_modules={'stereo_neck':route.encoder.neck,'idisp':route.idisp,'aggregation':route.idisp.aggregation}
        profile_rows=[]
        for fid in ids:
            item=next(item for item in decoded if item[0]['frame_id']==fid)
            with ModuleIntervals(interval_modules,device) as spans:
                route.run(frame(item))
            profile_rows.append(dict(frame_id=fid,module_intervals=spans.summary()))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as profiler:
                route.run(frame(item))
            averages=profiler.key_averages()
            (out/('profile-'+fid+'.txt')).write_text(averages.table(sort_by='self_cuda_time_total',row_limit=60))
            table=[dict(key=e.key,calls=e.count,self_cpu_us=e.self_cpu_time_total,self_cuda_us=e.self_cuda_time_total) for e in averages]
            (out/('profile-'+fid+'.json')).write_text(json.dumps(table,indent=2)+'\n')
        (out/'module-spans.json').write_text(json.dumps(profile_rows,indent=2)+'\n')
    print('DONE',str(out),flush=True)


if __name__=='__main__':main()
