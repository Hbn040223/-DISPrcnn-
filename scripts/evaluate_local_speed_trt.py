"""Automatic internal32 evaluation of every adaptation checkpoint; server only."""
import argparse,json,sys,os
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trt-root',type=Path,required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output,snapshot
    out=checked_output(ROOT,a.output);out.mkdir(parents=True,exist_ok=False)
    for k in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','XDG_CACHE_HOME'):os.environ[k]=str(out/'cache'/k)
    import torch,numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.speed_candidates import TrimmedStereoEncoder,HostPostprocessFrontend
    from lightbackbone_stereo_yolo.foreground.speed_loading import load_adaptation
    from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids,disparity_pair_metrics
    from lightbackbone_stereo_yolo.training_metrics import _pairwise_iou
    torch.set_num_threads(2);torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    run=ROOT/'outputs/local-speed-20261204';assets=run/'assets';device=torch.device('cuda:0')
    rows=[r for r in json.loads(a.manifest.read_text()) if r['role']=='selection']
    if len(rows)!=32:raise ValueError('frozen internal32 required')
    route=RouteB.from_weights(assets/'yolo26n-seg.pt',assets/'best_r2.pt',device,assets/'endpoint-2000.pt')
    route.frontend=HostPostprocessFrontend(route.frontend)
    route.encoder=TrimmedStereoEncoder(route.frontend,route.encoder.neck).eval()
    route.stereo_right_only=True;route.mask_sampler=sample_candidate_masks
    decoded=[]
    for row in rows:
        rgb=[torch.from_numpy(np.array(Image.open(row['paths'][side]).convert('RGB'))).permute(2,0,1) for side in ('left','right')]
        hw=tuple(rgb[0].shape[-2:]);cal=row['calibration']
        frame=StereoFrame(row['frame_id'],*rgb,RectifiedCalibration(cal['fb'],cal['cx_offset']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
        labels=torch.from_numpy(np.array(Image.open(row['paths']['instance']),dtype=np.int64))
        truth=torch.from_numpy(np.array(Image.open(row['paths']['disparity']),dtype=np.float32)/256.)
        noc=torch.from_numpy(np.array(Image.open(row['paths']['nonoccluded']),dtype=np.float32)>0)
        decoded.append((row,frame,labels,truth,noc))
    def acquire(item):
        row,frame,label,truth,noc=item
        start=perf_counter();result=route.run(frame,budget_s=.150);elapsed=(perf_counter()-start)*1000
        if result.frame_status!='complete':raise RuntimeError(str(result.frame_failure_reason))
        maps,masks=project_foreground_grids(result.disparity_raw_px,result.foreground_valid,result.roi_geometry,truth.shape)
        front=route.last_trace['candidates'];boxes=torch.tensor(front['boxes_original']).reshape(-1,4)
        targets={}
        for obj in row['objects']:
            group='person' if obj['group']=='rider' else obj['group']
            box=torch.tensor(obj['box'],dtype=torch.float32).reshape(1,4)
            ious=_pairwise_iou(boxes,box)[:,0]
            ids=[i for i,g in enumerate(front['target_groups']) if g==group and ious[i]>=.5]
            prediction=torch.zeros_like(truth);valid=torch.zeros_like(label,dtype=torch.bool)
            for i in sorted(ids,key=lambda i:-front['scores'][i]):
                identity=front['model_instance_ids'][i]
                if identity not in result.instance_ids:continue
                pos=result.instance_ids.index(identity);fill=masks[pos]&~valid
                prediction[fill]=maps[pos][fill];valid|=masks[pos]
            targets[obj['instance_value']]=(prediction,valid,bool(ids))
        return targets,dict(frame_id=frame.frame_id,service_ms=elapsed,windows=len(route.last_trace.get('window_owner_candidate_indices',[])),
            result=snapshot(result),trace=snapshot(route.last_trace))
    from lightbackbone_stereo_yolo.foreground.speed_attribution import attribute_frame
    from zipfile import ZipFile
    from diagnose_pred_roi import _rectified_calibration
    dataset=Path(rows[0]['paths']['left']).parents[2]
    with ZipFile(dataset/'data_scene_flow_calib.zip') as archive:
        cal=_rectified_calibration(archive,'000005_10')
    rgb=[torch.from_numpy(np.array(Image.open(dataset/'training'/side/'000005_10.png').convert('RGB'))).permute(2,0,1) for side in ('image_2','image_3')]
    hw=tuple(rgb[0].shape[-2:])
    heavy=StereoFrame('000005_10',*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
    def profile_route(current):
        profiles=[]
        for frame in (decoded[0][1],heavy):
            for _ in range(4):
                result=current.run(frame)
                if result.frame_status!='complete':raise RuntimeError(result.frame_failure_reason)
            profiles.append(attribute_frame(current,frame))
        return profiles
    (out/'pytorch-attribution.json').write_text(json.dumps(profile_route(route),indent=2)+'\n')
    baseline={};rawbase=[]
    for item in decoded:
        values,raw=acquire(item);baseline[item[0]['frame_id']]=values;rawbase.append(raw)
    torch.save(rawbase,out/'baseline-outputs.pt')
    reports=[]
    paths=['fp32','fp16']

    for path in paths:
        from lightbackbone_stereo_yolo.foreground import speed_trt
        route=RouteB.from_weights(assets/'yolo26n-seg.pt',assets/'best_r2.pt',device,assets/'endpoint-2000.pt')
        route.frontend=HostPostprocessFrontend(route.frontend)
        route.stereo_right_only=True;route.mask_sampler=sample_candidate_masks
        calls=speed_trt.configure(route,a.trt_root/path,(384,1248),path,True,True)
        provenance=dict(arm='trt-'+path,step=0,directory=str(a.trt_root/path))
        (out/('trt-'+path+'-attribution.json')).write_text(json.dumps(profile_route(route),indent=2)+'\n')
        buffers={};targets=[];raws=[]
        for item in decoded:
            row,frame,label,truth,noc=item;values,raw=acquire(item);raws.append(raw)
            cal=row['calibration'];gtvalid=torch.isfinite(truth)&(truth>cal['cx_offset'])
            near=cal['fb']/(truth-cal['cx_offset']).clamp_min(1e-6)<=10
            for obj in row['objects']:
                identity=obj['instance_value'];ref,rv,found=baseline[frame.frame_id][identity];pred,cv,discovered=values[identity]
                group='train_diagnostic' if obj['source_category']==31 else obj['group']
                record=dict(frame_id=frame.frame_id,instance_value=identity,group=group,discovered=discovered,baseline_discovered=found,scopes={})
                gt=(label==identity)&gtvalid
                for scope,base in [('all',gt),('near',gt&near),('nonoccluded',gt&noc)]:
                    metrics=disparity_pair_metrics(ref,rv,pred,cv,truth,base)
                    record['scopes'][scope]=metrics
                    for field,fieldpred,valid in [('reference',ref,rv),('candidate',pred,cv),('common_reference',ref,rv&cv),('common_candidate',pred,rv&cv)]:
                        select=base&valid
                        err=(fieldpred-truth).abs()[select];gtvalues=truth[select]
                        z=cal['fb']/(fieldpred[select]-cal['cx_offset']).clamp_min(1e-6)
                        zg=cal['fb']/(gtvalues-cal['cx_offset']).clamp_min(1e-6)
                        buffers.setdefault((group,scope,field),[]).append((int(base.sum()),err,gtvalues,(z-zg).abs()))
                record['neighbor_pixels']=int((cv&(label>0)&(label!=identity)).sum())
                record['baseline_neighbor_pixels']=int((rv&(label>0)&(label!=identity)).sum())
                targets.append(record)
        summary={}
        for key,items in buffers.items():
            denom=sum(x[0] for x in items);err=torch.cat([x[1] for x in items]);truth=torch.cat([x[2] for x in items]);depth=torch.cat([x[3] for x in items])
            summary[':'.join(key)]=dict(gt_pixels=denom,pixels=len(err),coverage=len(err)/denom if denom else None,
                epe=float(err.mean()) if len(err) else None,d1=float(((err>3)&(err>.05*truth.abs())).float().mean()) if len(err) else None,
                p95=float(torch.quantile(err,.95)) if len(err) else None,depth_mae_m=float(depth.mean()) if len(depth) else None,
                depth_p95_m=float(torch.quantile(depth,.95)) if len(depth) else None)
        losses=[];missing=[]
        for group in ('vehicle','person','two_wheeler'):
            for scope in ('all','near'):
                ref=summary.get(group+':'+scope+':reference');cand=summary.get(group+':'+scope+':candidate')
                if not ref or not ref['pixels']:missing.append(group+':'+scope);continue
                if cand['pixels']<ref['pixels']:losses.append(group+':'+scope+':coverage')
                for field in ('candidate','common_candidate'):
                    c=summary[group+':'+scope+':'+field];r=summary[group+':'+scope+':'+('reference' if field=='candidate' else 'common_reference')]
                    for metric in ('epe','d1','p95'):
                        if c[metric] is not None and r[metric] is not None and c[metric]>r[metric]:losses.append(group+':'+scope+':'+field+':'+metric)
        for t in targets:
            m=t['scopes']['near']
            if t['group'] in ('vehicle','person','two_wheeler') and m['reference']['pixels'] and not m['candidate']['pixels']:losses.append('near-instance:'+t['frame_id']+':'+str(t['instance_value']))
        report=dict(provenance=provenance,summary=summary,targets=targets,observed_regressions=losses,missing_support=missing,
            quality_classification='observed-regression-needs-confirmation' if losses else 'unverified',formal_acceptance=False,
            role='internal32 automatic; unknown drive overlap; no independent generalization claim')
        label=provenance['arm']+'-%06d'%provenance['step']
        torch.save(raws,out/(label+'-outputs.pt'))
        (out/(label+'.json')).write_text(json.dumps(report,indent=2)+'\n')
        reports.append(dict(label=label,regressions=len(losses),missing=missing))
        print('EVALUATED',label,len(losses),flush=True)
    (out/'result.json').write_text(json.dumps(dict(checkpoints=reports,complete=True,quality_accepted=False),indent=2)+'\n')
    import runpy
    ids=','.join(r['frame_id'] for r in rows)
    for precision in ('fp32','fp16'):
        sys.argv=['benchmark_local_speed_frames.py','--dataset',str(dataset),'--calibration-zip',str(dataset/'data_scene_flow_calib.zip'),
            '--comparison','trt-stream','--precision',precision,'--trt-root',str(a.trt_root),'--frames',ids,'--rounds','12',
            '--output-dir',str(out/('serial-stream-'+precision))]
        runpy.run_path(str(ROOT/'scripts/benchmark_local_speed_frames.py'),run_name='__main__')

if __name__=='__main__':main()



