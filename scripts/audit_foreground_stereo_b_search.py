from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
import torch
from zipfile import ZipFile
root=Path('/home/huangbining/reproduce/foreground-stereo-route-b-20261203')
sys.path[:0]=[str(root/'src'),str(root/'scripts')]
from lightbackbone_stereo_yolo.foreground.contracts import RoiGeometry
from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids
from diagnose_pred_roi import _rectified_calibration
torch.set_num_threads(2)
run=root/'outputs/foreground-stereo-route-b-20261203/rb1-040'
quality=root/'outputs/foreground-stereo-route-b-20261203/rb1-vs-ref'
report=json.loads((quality/'rb1-quality.json').read_text())
rows=[]
with ZipFile('/home/huangbining/datasets/KITTI2015/data_scene_flow_calib.zip') as calibration,torch.inference_mode():
 for f in report['frames']:
  fid=f['frame_id']; meta=json.loads((run/(fid+'.json')).read_text())
  trace=meta['trace']; candidates=trace['candidates']; ids=candidates['model_instance_ids']
  with np.load(run/(fid+'.npz')) as a:
   raw=torch.from_numpy(a['disparity_raw_px']); valid=torch.from_numpy(a['foreground_valid'])
   windows=torch.from_numpy(a['roi_windows']); delivered=a['instance_ids'].tolist()
  label=torch.from_numpy(np.array(Image.open('/home/huangbining/datasets/KITTI2015/training/instance/'+fid+'.png'),dtype=np.int64))
  truth=torch.from_numpy(np.array(Image.open('/home/huangbining/datasets/KITTI2015/training/disp_occ_0/'+fid+'.png'),dtype=np.float32)/256.)
  ignore=torch.from_numpy(np.array(Image.open('/home/huangbining/datasets/KITTI2015/rpn_annotations_v1/ignore_masks/'+fid+'.png'))>0)
  h,w=label.shape; cal=_rectified_calibration(calibration,fid)
  known=torch.isfinite(truth)&(truth-cal['cx_delta_px']>0)&~ignore
  near=known&(cal['bf_px_m']/(truth-cal['cx_delta_px'])<=10)
  x=(torch.arange(w)+.5)[None].expand(h,-1); y=(torch.arange(h)+.5)[:,None].expand(-1,w)
  right_x=x-truth; visible=(right_x>=0)&(right_x<w)
  maps,masks=project_foreground_grids(raw,valid,RoiGeometry(windows,(56,56)),(h,w))
  for t in f['targets']:
   gt=(label==t['source_instance_value'])&near
   if not gt.any(): continue
   associated=t['associated_candidate_ids']
   prediction=torch.zeros(h,w); predicted=torch.zeros(h,w,dtype=torch.bool)
   any_support=torch.zeros(h,w,dtype=torch.bool); selected_support=torch.zeros_like(any_support)
   for ident in sorted(associated,key=lambda ident:-candidates['scores'][ids.index(ident)]):
    owner=ids.index(ident); box=candidates['boxes_original'][owner]
    cw=min(w,box[2]-box[0]+32); ch=min(h,box[3]-box[1]+32)
    cl=min(max(0,box[0]-16),w-cw); top=min(max(0,box[1]-16),h-ch)
    inside=(x>=cl)&(x<cl+cw)&(y>=top)&(y<top+ch)
    for owner_index,shift in zip(trace['window_owner_candidate_indices'],trace['window_shifts_raw_px']):
     if owner_index==owner:
      residual=(truth-shift)/(cw/56)
      xr=cl-shift
      supported=inside&(residual.abs()<=16)&(right_x>=xr)&(right_x<xr+cw)&visible
      any_support|=supported
    if ident in delivered:
     oi=delivered.index(ident); win=windows[oi]; shift=float(win[0]-win[1]); scale=float(win[3])/56
     selected_support|=inside&(((truth-shift)/scale).abs()<=16)&(right_x>=float(win[1]))&(right_x<float(win[1]+win[3]))&visible
     fill=masks[oi]&~predicted; prediction[fill]=maps[oi][fill]; predicted|=masks[oi]
   error=(prediction-truth).abs(); bad=predicted&gt&(error>3)&(error>.05*truth.abs())
   row=dict(frame_id=fid,group=t['group'],instance_value=t['source_instance_value'],near_gt_pixels=int(gt.sum()),
    near_right_fov_pixels=int((gt&visible).sum()),near_unobservable_pixels=int((gt&~visible).sum()),
    near_output_pixels=int((gt&predicted).sum()),near_missing_observable_pixels=int((gt&visible&~predicted).sum()),
    near_any_proposal_supported_pixels=int((gt&any_support).sum()),near_selected_supported_pixels=int((gt&selected_support).sum()),
    near_bad_pixels=int(bad.sum()),near_bad_selected_supported=int((bad&selected_support).sum()),
    near_bad_outside_selected_support=int((bad&~selected_support).sum()),associated_candidate_ids=associated)
   rows.append(row)
summary={group:{key:sum(row[key] for row in rows if row['group']==group) for key in rows[0] if key not in ['frame_id','group','instance_value','associated_candidate_ids']}
 for group in ['vehicle','person']}
result=dict(scope='fixed saved outputs only; geometric search support, not occlusion certification',summary=summary,rows=rows,
 no_reinference=True,no_training=True,unobservable_GT_kept_in_original_denominator=True)
(quality/'search-support-audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
