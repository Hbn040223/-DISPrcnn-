"""No model inference: decompose saved40 coverage, bias and hard instances using real GT/masks."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('gt-dir','cost-dir','b-dir','a-dir','quality','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output
    a.output=checked_b_output(ROOT,a.output);a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry,ImageGeometry
    from lightbackbone_stereo_yolo.foreground.official_frontend import CompactMask
    from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids
    from lightbackbone_stereo_yolo.foreground.diagnostics import missing_partition,error_summary
    torch.set_num_threads(2)
    quality=json.loads(a.quality.read_text(encoding='utf-8'));cost=json.loads((a.cost_dir/'cost-preflight.json').read_text(encoding='utf-8'))
    cost_rows={r['frame_id']:r for r in cost['rows'] if r['arm']=='COST-SEG-NATIVE' and r['dataset']=='KITTI_Stereo2015'}
    rows=[];buffers={};totals={}
    for frame in quality['frames']:
        fid=frame['frame_id'];folder=a.gt_dir/fid
        label=torch.from_numpy(np.array(Image.open(folder/'instance.png'),dtype=np.int64))
        truth=torch.from_numpy(np.array(Image.open(folder/'disparity.png'),dtype=np.float32)/256.)
        noc=torch.from_numpy(np.array(Image.open(folder/'nonoccluded.png'),dtype=np.float32)/256.)>0
        ignore=torch.from_numpy(np.array(Image.open(folder/'ignore.png'))>0)
        h,w=truth.shape
        # KITTI images here have cx_delta=0, as frozen calibration verified.
        # Per-target near membership is reused from quality solely via its GT source masks below.
        meta=json.loads((a.b_dir/(fid+'.json')).read_text(encoding='utf-8'))
        btrace=meta['trace'];candidates=btrace['candidates'];ids=candidates['model_instance_ids']
        g=cost_rows[fid]['geometry'];geom=ImageGeometry(tuple(g['original_hw']),tuple(g['input_hw']),tuple(g['scale_xy']),tuple(g['pad_left_top']))
        full=RoiGeometry(torch.tensor([[0.,0.,0.,float(w),float(h)]]),(h,w))
        raw_masks={}
        compact=[]
        with np.load(a.cost_dir/('COST-SEG-NATIVE-KITTI_Stereo2015-'+fid+'.npz')) as archive:
            for i,extent in enumerate(archive['mask_crops_xyxy']):
                mask=CompactMask.from_crop(archive['mask_'+str(i)],extent,geom);compact.append(mask)
                raw_masks[i]=mask.sample(full)[0]
        fields={}
        for name,folder_run in [('A',a.a_dir),('B',a.b_dir)]:
            m=json.loads((folder_run/(fid+'.json')).read_text(encoding='utf-8'))
            with np.load(folder_run/(fid+'.npz')) as archive:
                disparity=torch.from_numpy(archive['disparity_raw_px']);valid=torch.from_numpy(archive['foreground_valid'])
                geometry=RoiGeometry(torch.from_numpy(archive['roi_windows']),tuple(disparity.shape[-2:]))
                maps,masks=project_foreground_grids(disparity,valid,geometry,(h,w))
                delivered=archive['instance_ids'].tolist()
                grid_masks=[]
                for oi,identity in enumerate(delivered):
                    source=compact[ids.index(identity)].sample(geometry.select(oi))
                    _,projected=project_foreground_grids(torch.ones_like(source,dtype=torch.float32),source,geometry.select(oi),(h,w))
                    grid_masks.append(projected[0])
            owners=m['trace'].get('window_owner_candidate_indices',[])
            localized_ids={m['trace']['candidates']['model_instance_ids'][i] for i in owners}
            fields[name]=(maps,masks,delivered,grid_masks,localized_ids)
        for target in frame['targets']:
            group=target['group'];associated=target['associated_candidate_ids'];gt=(label==target['source_instance_value'])&(truth>0)&~ignore
            raw=torch.stack([raw_masks[ids.index(i)] for i in associated]).any(0) if associated else torch.zeros_like(gt)
            value=dict(frame_id=fid,annotation_id=target['annotation_id'],instance_value=target['source_instance_value'],group=group,associated_ids=associated,
                gt_valid=int(gt.sum()),gt_nonoccluded=int((gt&noc).sum()),raw_mask_gt_pixels=int((raw&gt).sum()),arms={})
            outputs={}
            for arm,(maps,masks,delivered,grid_masks,localized_ids) in fields.items():
                prediction=torch.zeros_like(truth);valid=torch.zeros_like(gt);grid_mask=torch.zeros_like(gt)
                for identity in sorted(associated,key=lambda identity:-candidates['scores'][ids.index(identity)]):
                    if identity not in delivered:continue
                    pos=delivered.index(identity);fill=masks[pos]&~valid;prediction[fill]=maps[pos][fill];valid|=masks[pos];grid_mask|=grid_masks[pos]
                outputs[arm]=(prediction,valid)
                partition=missing_partition(gt,bool(associated),raw,grid_mask,valid,localized=bool(set(associated)&localized_ids))
                value['arms'][arm]=dict(missing=partition,all=error_summary(prediction,truth,valid&gt),nonoccluded=error_summary(prediction,truth,valid&gt&noc))
                total=totals.setdefault(group+':'+arm,{k:0 for k in partition})
                for key,count in partition.items():total[key]+=count
            common=outputs['A'][1]&outputs['B'][1]&gt
            for arm,(prediction,valid) in outputs.items():
                for scope,base in [('all',gt),('nonoccluded',gt&noc),('common',common)]:
                    selected=valid&base
                    key=group+':'+scope+':'+arm
                    buffers.setdefault(key,[]).append((prediction[selected]-truth[selected]).double())
                value['arms'][arm]['common']=error_summary(prediction,truth,common)
            rows.append(value)
        print('DIAG',fid,flush=True)
    summary={}
    for key,parts in buffers.items():
        signed=torch.cat(parts)
        summary[key]=dict(pixels=len(signed),epe=float(signed.abs().mean()) if len(signed) else None,
            signed_mean=float(signed.mean()) if len(signed) else None,signed_median=float(signed.quantile(.5)) if len(signed) else None,
            p95_abs=float(signed.abs().quantile(.95)) if len(signed) else None)
    report=dict(scope='saved40 no reinference; all GT valid pixels kept; stage masks diagnostic, not occlusion certification',
        summaries=summary,coverage_partitions=totals,targets=rows)
    (a.output/'stage-diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
