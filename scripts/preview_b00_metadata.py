"""Render TRT FP32 B00 + CPU metadata outputs from the three timed KITTI source frames."""
import os
import json
import time
import pathlib
import subprocess
from zipfile import ZipFile
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--experiment-root',type=pathlib.Path,required=True)
parser.add_argument('--engine-dir',type=pathlib.Path,required=True)
parser.add_argument('--kitti-root',type=pathlib.Path,required=True)
parser.add_argument('--output',type=pathlib.Path,required=True)
args=parser.parse_args()
E=args.experiment_root
out=args.output
out.mkdir()
cards=[r.split(', ') for r in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()]
gpu=max(cards,key=lambda r:int(r[2]))
os.environ['CUDA_VISIBLE_DEVICES']=gpu[1]
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from lightbackbone_stereo_yolo.foreground.route_b import RouteB
from lightbackbone_stereo_yolo.foreground.speed_front_metadata import MetadataFrontend
from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
from lightbackbone_stereo_yolo.foreground import speed_trt
from lightbackbone_stereo_yolo.foreground.evaluation import project_foreground_grids
from diagnose_pred_roi import _rectified_calibration
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.deterministic=True
a=E/'assets'
route=RouteB.from_weights(a/'yolo26n-seg.pt',a/'best_r2.pt',torch.device('cuda:0'),a/'endpoint-2000.pt')
route.frontend=MetadataFrontend(route.frontend)
route.stereo_right_only=True
route.mask_sampler=sample_candidate_masks
speed_trt.configure(route,args.engine_dir,(384,1248),'fp32',True,True)
dataset=args.kitti_root
labels=['000058_10','000004_10','000005_10']
fig,axes=plt.subplots(3,2,figsize=(18,9),layout='constrained')
norm=Normalize(0,50,clip=True)
cmap=plt.get_cmap('turbo_r')
ledger=[]
with ZipFile(dataset/'data_scene_flow_calib.zip') as archive,torch.inference_mode():
    for row,fid in enumerate(labels):
        imgs=[np.array(Image.open(dataset/'training'/name/(fid+'.png')).convert('RGB')) for name in ('image_2','image_3')]
        rgb=[torch.from_numpy(x).permute(2,0,1) for x in imgs]
        hw=tuple(rgb[0].shape[-2:])
        cal=_rectified_calibration(archive,fid)
        frame=StereoFrame(fid,*rgb,RectifiedCalibration(cal['bf_px_m'],cal['cx_delta_px']),time.perf_counter(),ImageGeometry(hw,hw,(1.,1.),(0.,0.)))
        result=route.run(frame,budget_s=.150)
        if result.frame_status!='complete':raise ValueError(str(result.frame_failure_reason))
        maps,mask=project_foreground_grids(result.disparity_raw_px,result.foreground_valid,result.roi_geometry,hw)
        delta=maps-cal['cx_delta_px']
        depth=torch.where(mask&(delta>0),cal['bf_px_m']/delta,torch.inf)
        front=route.last_trace['candidates']
        boxes=dict(zip(front['model_instance_ids'],front['boxes_original']))
        vals=[]
        for i,ident in enumerate(result.instance_ids):
            x0,y0,x1,y1=boxes[ident]
            valid=depth[i].isfinite()
            median=float(depth[i][valid].median()) if valid.any() else None
            vals.append(dict(id=ident,group=result.target_groups[i],distance_m=median,valid_pixels=int(valid.sum())))
            if median is not None:
                color=cmap(norm(median))
                axes[row,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=1.25))
                axes[row,0].text(x0,max(y0-2,12),f'{median:.1f} m',fontsize=7,color='white',bbox=dict(facecolor='#17202a',alpha=.82,pad=1,edgecolor='none'))
        nearest=depth.amin(0).numpy() if len(depth) else np.full(hw,np.inf)
        overlay=cmap(norm(np.where(np.isfinite(nearest),nearest,0)))
        overlay[:,:,3]=np.isfinite(nearest)*.77
        axes[row,0].imshow(imgs[0],zorder=-1)
        axes[row,1].imshow(imgs[0],zorder=-1)
        axes[row,1].imshow(overlay)
        w=len(route.last_trace.get('window_owner_candidate_indices',[]))
        axes[row,0].set_title(f'{fid} | {w} match windows | {len(result.instance_ids)} delivered objects',loc='left',fontsize=11)
        axes[row,1].set_title('Projected foreground depth',loc='left',fontsize=11)
        for ax in axes[row]:ax.axis('off')
        ledger.append(dict(frame_id=fid,windows=w,objects=vals))
fig.suptitle('KITTI Stereo 2015  |  TensorRT FP32 B00  |  Route B 56 x 56 / 33 bins',fontsize=15)
fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes[:,1],shrink=.84,pad=.015,label='Predicted depth (m), colors clipped at 50 m')
fig.savefig(out/'kitti-fp32.png',dpi=150)
(out/'objects.json').write_text(json.dumps(dict(gpu=gpu,frames=ledger),indent=2))
