"""P0 fixed local workload: same B1 windows, native FP32 A/B features, no inference ranking."""
from pathlib import Path
import argparse,json,os,sys,hashlib
from time import perf_counter
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','frozen-run','frontend-weights','reference-weights','candidate','source','calibration-zip','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output
    out=checked_b_output(ROOT,a.output);out.mkdir(parents=True,exist_ok=False)
    for variable,folder in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda')]:os.environ[variable]=str(out/'cache'/folder)
    os.environ['YOLO_AUTOINSTALL']='false'
    import torch,numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.reference_a_control import RouteA
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
    from lightbackbone_stereo_yolo.foreground.local_adapter import make_local_crop,crop_geometry,grid_centres
    from lightbackbone_stereo_yolo.local_aggregation import AttentionPyramid
    from lightbackbone_stereo_yolo.roi import sample_roi_feature
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    b=RouteB.from_weights(a.frontend_weights,a.reference_weights,device,a.candidate)
    control=RouteA.from_checkpoint(a.reference_weights,a.source,device)
    saved=json.loads((a.frozen_run/'rb1-run.json').read_text());ordered=sorted(saved['rows'],key=lambda r:len(r['trace']['window_owner_candidate_indices']))
    ids=list(dict.fromkeys(ordered[i]['frame_id'] for i in (0,len(ordered)//2,-1)))
    manifest={r['canonical_frame_id']:r for r in map(json.loads,a.manifest.read_text().splitlines()) if r['dataset']=='KITTI_Stereo2015'}
    results=[]
    with ZipFile(a.calibration_zip) as archive,torch.inference_mode():
        for fid in ids:
            row=manifest[fid];rgb=[torch.from_numpy(np.array(Image.open(row[s]).convert('RGB'))).permute(2,0,1) for s in ('left','right')]
            h,w=rgb[0].shape[-2:];cal=_rectified_calibration(archive,fid)
            frame=StereoFrame(fid,*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),perf_counter(),ImageGeometry((h,w),(h,w),(1.,1.),(0.,0.)))
            b.frontend(frame)
            fb=b.encoder(*[(x.float()/255.)[None].to(device) for x in rgb])
            mean=torch.tensor(control.normalization['mean'])[:,None,None];std=torch.tensor(control.normalization['std'])[:,None,None]
            fa=control.encoder(*[((x.float()/255.-mean)/std)[None].to(device) for x in rgb])
            meta=json.loads((a.frozen_run/(fid+'.json')).read_text());trace=meta['trace'];owners=trace['window_owner_candidate_indices'];shifts=trace['window_shifts_raw_px']
            count=len(owners);boxes=torch.tensor(trace['candidates']['boxes_original'],device=device)[torch.tensor(owners,device=device)]
            crop=make_local_crop(boxes,torch.tensor(shifts,device=device),(h,w));geometry=crop_geometry(crop)
            xy,rxy=grid_centres(geometry);valid=((xy[...,0]>=0)&(xy[...,0]<w)&(xy[...,1]>=0)&(xy[...,1]<h))[:,None]
            rvalid=((rxy[...,0]>=0)&(rxy[...,0]<w)&(rxy[...,1]>=0)&(rxy[...,1]<h))[:,None]
            def sample(features):
                return [sample_roi_feature(getattr(features,name).expand(count,-1,-1,-1),origin,crop,stride)[0]
                        for name,origin,stride in [('p2_left',crop.c_l,4),('p2_right',crop.c_r,4),('p3_left',crop.c_l,8),('p4_left',crop.c_l,16)]]
            inputs={'A':sample(fa),'B':sample(fb)}
            def forward(name):
                x=inputs[name];head=control.idisp if name=='A' else b.idisp
                return head(x[0],x[1],AttentionPyramid(x[0],x[2],x[3]),crop,valid,right_spatial_valid=rvalid)
            for name in ('A','B'):
                for _ in range(2):forward(name)
            rows=[]
            for repeat in range(8):
                for name in (('A','B') if repeat%2==0 else ('B','A')):
                    torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    wall=perf_counter();start.record();prediction=forward(name);end.record();end.synchronize()
                    rows.append(dict(arm=name,repeat=repeat,host_wall_ms=(perf_counter()-wall)*1000,cuda_stream_ms=start.elapsed_time(end)))
            record=dict(frame_id=fid,N=count,C=96,H=56,W=56,D=33,precision='fp32',candidate_window_sha256=hashlib.sha256(json.dumps([trace['candidates'],owners,shifts],sort_keys=True).encode()).hexdigest(),
                scope='preloaded same-window local head only; excludes frontend/backbone/sampling; values differ by trained feature/head, quality in separate full-chain control',rows=rows,
                summaries={name:dict(p50_host_ms=float(np.percentile([r['host_wall_ms'] for r in rows if r['arm']==name],50)),p95_host_ms=float(np.percentile([r['host_wall_ms'] for r in rows if r['arm']==name],95)),
                    p50_cuda_stream_ms=float(np.percentile([r['cuda_stream_ms'] for r in rows if r['arm']==name],50))) for name in ('A','B')})
            results.append(record);print('FIXED',fid,count,record['summaries'],flush=True)
    (out/'fixed-load.json').write_text(json.dumps(dict(shared_gpu=True,no_training=True,rows=results),indent=2)+'\n')


if __name__=='__main__':main()
