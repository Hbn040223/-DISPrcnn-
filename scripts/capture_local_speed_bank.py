"""Capture real B1 iDisp inputs; capture overhead is NOT a latency result."""
import argparse,hashlib,json,os,sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--calibration-zip',type=Path,required=True)
    p.add_argument('--frames',default='000005_10,000000_10,000058_10')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    out=args.output_dir.resolve()
    if (ROOT/'outputs/local-speed-20261204').resolve() not in out.parents: raise ValueError('task output required')
    out.mkdir(parents=True,exist_ok=False)
    for key in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH'):
        os.environ[key]=str(out/'cache'/key)
    os.environ['YOLO_AUTOINSTALL']='false'
    import torch,numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
    from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
    from diagnose_pred_roi import _rectified_calibration
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    assets=ROOT/'outputs/local-speed-20261204/assets'
    route=RouteB.from_weights(assets/'yolo26n-seg.pt',assets/'best_r2.pt',device,assets/'endpoint-2000.pt')
    route.stereo_right_only=True
    route.mask_sampler=sample_candidate_masks
    original=route.idisp.forward
    captured=[]
    def capture(left,right,attention,crop,valid,*,right_spatial_valid):
        cpu=lambda x:x.detach().cpu().clone()
        captured.append(dict(left=cpu(left),right=cpu(right),p3=cpu(attention.p3),p4=cpu(attention.p4),
            spatial_valid=cpu(valid),right_spatial_valid=cpu(right_spatial_valid),
            crop={k:cpu(getattr(crop,k)) for k in ('c_l','c_r','c','y0','h_crop','w_roi','h_roi')}))
        return original(left,right,attention,crop,valid,right_spatial_valid=right_spatial_valid)
    route.idisp.forward=capture
    records=[]
    with ZipFile(args.calibration_zip) as archive,torch.inference_mode():
        for frame_id in args.frames.split(','):
            paths=[args.dataset/'training'/view/(frame_id+'.png') for view in ('image_2','image_3')]
            rgb=[torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).permute(2,0,1) for path in paths]
            if rgb[0].shape!=rgb[1].shape: raise ValueError('stereo geometry differs')
            hw=tuple(rgb[0].shape[-2:])
            cal=_rectified_calibration(archive,frame_id)
            frame=StereoFrame(frame_id,*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
            captured.clear()
            result=route.run(frame)
            if result.frame_status=='failed': raise RuntimeError(result.frame_failure_reason)
            if len(captured)!=1: raise RuntimeError('expected one nonempty B1 iDisp invocation')
            bank=captured[0]
            bank['provenance']=dict(kind='real_roi_features',source_frame=frame_id,native_hw=hw,
                image_sha256={view:hashlib.sha256(path.read_bytes()).hexdigest() for view,path in zip(('left','right'),paths)},
                weights=dict(route.weights_hashes),precision='pytorch fp32 TF32 off',actual_windows=len(bank['left']))
            target=out/(frame_id+'.pt')
            torch.save(bank,target)
            (out/(frame_id+'.json')).write_text(json.dumps(dict(provenance=bank['provenance'],trace=route.last_trace,frame_status=result.frame_status,capture_is_speed_result=False),indent=2)+'\n')
            records.append(dict(frame=frame_id,windows=len(bank['left']),bank=str(target)))
            print(records[-1],flush=True)
    (out/'result.json').write_text(json.dumps(dict(records=records,latency_acceptance=False,quality_acceptance=False),indent=2)+'\n')

if __name__=='__main__': main()
