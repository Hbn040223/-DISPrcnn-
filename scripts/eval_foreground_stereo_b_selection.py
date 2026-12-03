"""Descriptive GT-RoI capacity check on internal32; never checkpoint selection."""
from pathlib import Path
import argparse,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','weights','reference-weights','candidate','train-dir','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output
    a.output=checked_b_output(ROOT,a.output);a.output.mkdir(parents=True,exist_ok=False)
    for variable,folder in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),('XDG_CACHE_HOME','xdg')]:os.environ[variable]=str(a.output/'cache'/folder)
    os.environ['YOLO_AUTOINSTALL']='false'
    import numpy as np
    import torch
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.b_training import predict_rois,roi_truth
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256
    torch.set_num_threads(2);torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    route=RouteB.from_weights(a.weights,a.reference_weights,device)
    neck,head=route.encoder.neck,route.idisp
    initial_neck={k:v.cpu().clone() for k,v in neck.state_dict().items()}
    initial_head={k:v.cpu().clone() for k,v in head.state_dict().items()}
    endpoint=torch.load(a.candidate,map_location='cpu',weights_only=True)
    manifest=json.loads(a.manifest.read_text());by_id={r['frame_id']:r for r in manifest}
    first=json.loads((a.train_dir/'updates.jsonl').read_text().splitlines()[0])
    row=by_id[first['frame_id']]
    features=torch.load(a.train_dir/'frozen-features'/(row['frame_id']+'.pt'),map_location='cpu',weights_only=True)
    def labels(row):
        return [torch.from_numpy(np.array(Image.open(row['paths'][key]),dtype=np.int64 if key=='instance' else np.float32)).to(device)/(256. if key!='instance' else 1.)
                for key in ('disparity','instance','nonoccluded')]
    def forward(row,objects,left,right):
        prediction,geometry=predict_rois(neck,head,left,right,torch.tensor([x['box'] for x in objects],device=device,dtype=torch.float32),
            torch.tensor([x['gt_centre_shift'] for x in objects],device=device),row['image_hw'])
        truth,valid,supported=roi_truth(*labels(row),[x['instance_value'] for x in objects],geometry,row['calibration']['cx_offset'])
        return prediction,truth,valid,supported
    with torch.no_grad():
        objects={x['instance_value']:x for x in row['objects']}
        left,right=[{k:v.to(device) for k,v in features[side].items()} for side in ('left','right')]
        prediction,truth,valid,_=forward(row,[objects[v] for v in first['instance_values']],left,right)
        first_loss=float(torch.nn.functional.smooth_l1_loss(prediction.absolute[valid],truth[valid]))
        assert abs(first_loss-first['loss'])<1e-6,(first_loss,first['loss'])
    errors={};rows=[]
    with torch.inference_mode():
        for row in [r for r in manifest if r['role']=='selection']:
            views=[]
            for side in ('left','right'):
                rgb=np.array(Image.open(row['paths'][side]).convert('RGB'))
                image,_=prepare_official_tensor(rgb,'native')
                views.append(route.frontend.shared.forward_right(image.to(device)))
            for offset in range(0,len(row['objects']),4):
                objects=row['objects'][offset:offset+4]
                if not objects:continue
                values={}
                for arm,nstate,hstate in [('initial',initial_neck,initial_head),('endpoint',endpoint['neck'],endpoint['idisp'])]:
                    neck.load_state_dict(nstate,strict=True);head.load_state_dict(hstate,strict=True)
                    pred,truth,valid,supported=forward(row,objects,*views)
                    assert torch.isfinite(pred.absolute[valid]).all()
                    values[arm]=((pred.absolute-truth).abs(),pred.valid&valid)
                common=values['initial'][1]&values['endpoint'][1]
                for index,obj in enumerate(objects):
                    near=valid[index]&(row['calibration']['fb']/(truth[index]-row['calibration']['cx_offset']).clamp_min(1e-6)<=10)
                    for scope,base in [('all',valid[index]),('near',near)]:
                        for arm in ('initial','endpoint'):
                            selected=base&common[index]
                            absolute=values[arm][0][index][selected]
                            gt=truth[index][selected]
                            bad=(absolute>3)&(absolute/gt.clamp_min(1e-6)>.05)
                            key=':'.join([obj['group'],scope,arm])
                            errors.setdefault(key,[]).append((absolute.cpu(),bad.cpu()))
                    rows.append(dict(frame_id=row['frame_id'],instance_value=obj['instance_value'],group=obj['group'],
                        gt_grid_pixels=int(valid[index].sum()),near_gt_grid_pixels=int(near.sum()),
                        common_grid_pixels=int(common[index].sum()),unsupported_gt_grid_pixels=int((valid[index]&~supported[index]).sum())))
            print('INTERNAL',row['frame_id'],flush=True)
    summary={}
    for key,items in errors.items():
        absolute=torch.cat([x[0] for x in items]);bad=torch.cat([x[1] for x in items])
        summary[key]=dict(pixels=len(absolute),epe=float(absolute.mean()) if len(absolute) else None,
            d1=float(bad.float().mean()) if len(bad) else None,p95_abs=float(torch.quantile(absolute,.95)) if len(absolute) else None)
    report=dict(role='internal descriptive selection32; no checkpoint selection',frames=32,
        task='GT RoIs and GT median shifts; fixed56 sampled foreground nonoccluded pixels; not automatic whole-body discovery/coverage',
        initial_reconstruction_first_loss=first_loss,recorded_first_loss=first['loss'],first_loss_parity=True,
        candidate_sha256=file_sha256(a.candidate),formal_acceptance=False,rows=rows,summary=summary)
    (a.output/'internal-selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
