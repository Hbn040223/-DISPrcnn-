"""Internal32 automatic pipeline: explicit GT instances, all denominators, no checkpoint selection."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','run-dir','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output
    a.output=checked_b_output(ROOT,a.output);a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
    from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids,unique_group_matches
    from lightbackbone_stereo_yolo.foreground.diagnostics import error_summary
    from lightbackbone_stereo_yolo.training_metrics import _pairwise_iou
    torch.set_num_threads(2)
    manifest=[r for r in json.loads(a.manifest.read_text()) if r['role']=='selection'];assert len(manifest)==32
    targets=[];buffers={}
    for row in manifest:
        fid=row['frame_id'];meta=json.loads((a.run_dir/(fid+'.json')).read_text());front=meta['trace']['candidates']
        label=torch.from_numpy(np.array(Image.open(row['paths']['instance']),dtype=np.int64))
        truth=torch.from_numpy(np.array(Image.open(row['paths']['disparity']),dtype=np.float32)/256.)
        noc=torch.from_numpy(np.array(Image.open(row['paths']['nonoccluded']),dtype=np.float32)/256.)>0
        h,w=truth.shape;cal=row['calibration'];valid_gt=(truth>cal['cx_offset'])&torch.isfinite(truth)
        near=valid_gt&(cal['fb']/(truth-cal['cx_offset']).clamp_min(1e-6)<=10)
        with np.load(a.run_dir/(fid+'.npz')) as archive:
            raw=torch.from_numpy(archive['disparity_raw_px']);valid=torch.from_numpy(archive['foreground_valid']);delivered=archive['instance_ids'].tolist()
            geometry=RoiGeometry(torch.from_numpy(archive['roi_windows']),tuple(raw.shape[-2:]))
            maps,masks=project_foreground_grids(raw,valid,geometry,(h,w))
            raw_masks=[]
            for index,extent in enumerate(archive['mask_extents']):
                x0,y0,x1,y1=map(int,extent);m=torch.zeros(h,w,dtype=torch.bool)
                values=torch.from_numpy(archive['frontend_mask_'+str(index)]).bool()
                if x0<w and y0<h and values.numel():m[y0:min(y1,h),x0:min(x1,w)]=values[:max(0,min(y1,h)-y0),:max(0,min(x1,w)-x0)]
                raw_masks.append(m)
        boxes=torch.tensor(front['boxes_original']).reshape(-1,4)
        gtboxes=torch.tensor([o['box'] for o in row['objects']],dtype=torch.float32).reshape(-1,4)
        groups=[('person' if o['group']=='rider' else o['group']) if o['source_category']!=31 else 'train_diagnostic' for o in row['objects']]
        ious=_pairwise_iou(boxes,gtboxes);unique,ambiguous=unique_group_matches(ious,front['target_groups'],groups)
        for index,obj in enumerate(row['objects']):
            group='train_diagnostic' if obj['source_category']==31 else obj['group']
            gt=label==obj['instance_value'];support=gt&valid_gt
            associated=[i for i,g in enumerate(front['target_groups']) if g==groups[index] and ious[i,index]>=.5]
            raw_union=torch.stack([raw_masks[i] for i in associated]).any(0) if associated else torch.zeros_like(gt)
            prediction=torch.zeros_like(truth);output=torch.zeros_like(gt)
            for i in sorted(associated,key=lambda i:-front['scores'][i]):
                identity=front['model_instance_ids'][i]
                if identity not in delivered:continue
                pos=delivered.index(identity);fill=masks[pos]&~output;prediction[fill]=maps[pos][fill];output|=masks[pos]
            target=dict(frame_id=fid,instance_value=obj['instance_value'],source_category=obj['source_category'],group=group,
                unique_discovered=index in unique,eligible_candidates=len(associated),gt_foreground=int(gt.sum()),
                raw_mask_foreground=int((raw_union&gt).sum()),metrics={})
            for scope,base in [('all',support),('nonoccluded',support&noc),('near',support&near)]:
                selected=base&output
                target['metrics'][scope]=dict(gt_pixels=int(base.sum()),raw_mask_pixels=int((base&raw_union).sum()),
                    covered_pixels=int(selected.sum()),**error_summary(prediction,truth,selected))
                buffers.setdefault(group+':'+scope,[]).append((prediction[selected]-truth[selected],truth[selected]))
            targets.append(target)
        print('AUTO-METRICS',fid,flush=True)
    summaries={}
    for group in sorted({t['group'] for t in targets}):
        ts=[t for t in targets if t['group']==group]
        summary=dict(gt_instances=len(ts),unique_discovered=sum(t['unique_discovered'] for t in ts),
            eligible_gt=sum(t['eligible_candidates']>0 for t in ts),gt_foreground=sum(t['gt_foreground'] for t in ts),
            raw_mask_foreground=sum(t['raw_mask_foreground'] for t in ts))
        for scope in ('all','nonoccluded','near'):
            pairs=buffers.get(group+':'+scope,[]);signed=torch.cat([v[0] for v in pairs]);truth=torch.cat([v[1] for v in pairs])
            gt=sum(t['metrics'][scope]['gt_pixels'] for t in ts);covered=len(signed)
            summary[scope]=dict(gt_pixels=gt,covered_pixels=covered,coverage=covered/gt if gt else None,
                raw_mask_pixels=sum(t['metrics'][scope]['raw_mask_pixels'] for t in ts),
                **error_summary(signed+truth,truth,torch.ones_like(signed,dtype=torch.bool)))
        summaries[group]=summary
    report=dict(role='internal32 descriptive only; original post-run drive overlap audit applies',
        rider='separate rider25 body diagnostic associated to person only; never merged into cyclist/bicycle instance',
        train31='not requested COCO vehicle scope; reported separately',false_positives='unverified due group/unlabeled regions; unmatched predictions not declared false positives',
        checkpoint_selection=False,formal_acceptance=False,summaries=summaries,targets=targets)
    (a.output/'internal-auto-quality.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
