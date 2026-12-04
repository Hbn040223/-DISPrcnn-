"""Neck adaptation diagnostics; GT-RoI scores are not automatic quality acceptance."""
import torch


def validation_due(step):
    return 0 < step <= 6000 and step % 500 == 0


@torch.no_grad()
def validate_capacity(neck, head, rows, cache, device):
    import numpy as np
    from PIL import Image
    from .b_training import predict_rois, roi_truth
    buffers={}
    neck.eval();head.eval()
    try:
        for row in rows:
            if row['role']!='selection': continue
            left,right=[{k:v.to(device) for k,v in view.items()} for view in cache[row['frame_id']]]
            labels=[torch.from_numpy(np.array(Image.open(row['paths'][key]),dtype=np.int64 if key=='instance' else np.float32)).to(device)
                    for key in ('disparity','instance','nonoccluded')]
            labels[0]=labels[0]/256.;labels[2]=labels[2]/256.
            for start in range(0,len(row['objects']),4):
                objects=row['objects'][start:start+4]
                pred,geometry=predict_rois(neck,head,left,right,torch.tensor([o['box'] for o in objects],device=device,dtype=torch.float32),
                    torch.tensor([o['gt_centre_shift'] for o in objects],device=device),row['image_hw'])
                truth,valid,_=roi_truth(*labels,[o['instance_value'] for o in objects],geometry,row['calibration']['cx_offset'])
                for i,obj in enumerate(objects):
                    for scope in ('all','near'):
                        gt=valid[i]
                        if scope=='near':gt=gt & (row['calibration']['fb']/(truth[i]-row['calibration']['cx_offset']).clamp_min(1e-6)<=10)
                        selected=gt & pred.valid[i]
                        error=(pred.absolute[i]-truth[i]).abs()[selected]
                        if not torch.isfinite(error).all(): raise RuntimeError('nonfinite validation prediction')
                        key=obj['group']+':'+scope
                        buffers.setdefault(key,[]).append((int(gt.sum()),error.cpu(),truth[i][selected].cpu()))
        summary={}
        for key,values in buffers.items():
            gt=sum(v[0] for v in values);error=torch.cat([v[1] for v in values]);truth=torch.cat([v[2] for v in values])
            summary[key]=dict(gt_pixels=gt,pixels=len(error),coverage=len(error)/gt if gt else None,
                epe=float(error.mean()) if len(error) else None,
                d1=float(((error>3)&(error>.05*truth.abs())).float().mean()) if len(error) else None,
                p95=float(torch.quantile(error,.95)) if len(error) else None)
        return dict(kind='internal32 GT-RoI nonoccluded capacity diagnostic',summary=summary,
            automatic_pipeline_quality=False,checkpoint_selection=False,quality_accepted=False)
    finally:
        neck.train();head.train()
