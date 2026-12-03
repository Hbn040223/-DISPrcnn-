"""Fixed-geometry differentiable B stereo supervision, without detection GT or losses."""
import torch
from torch.nn import functional as F
from .route_b import stereo_pyramid
from .local_adapter import make_local_crop,crop_geometry,grid_centres,gt_search_support
from ..roi import sample_roi_feature
from ..local_aggregation import AttentionPyramid


def predict_rois(neck,idisp,left,right,boxes,shifts,image_hw):
    features=stereo_pyramid(neck,left,right,image_hw)
    crop=make_local_crop(boxes,shifts,image_hw)
    geometry=crop_geometry(crop)
    count=len(boxes)
    sampled=[sample_roi_feature(getattr(features,name).expand(count,-1,-1,-1),origin,crop,stride)[0]
             for name,origin,stride in [('p2_left',crop.c_l,4),('p2_right',crop.c_r,4),
                                      ('p3_left',crop.c_l,8),('p4_left',crop.c_l,16)]]
    xy,right_xy=grid_centres(geometry)
    height,width=image_hw
    valid=((xy[...,0]>=0)&(xy[...,0]<width)&(xy[...,1]>=0)&(xy[...,1]<height))[:,None]
    right_valid=((right_xy[...,0]>=0)&(right_xy[...,0]<width)&(right_xy[...,1]>=0)&(right_xy[...,1]<height))[:,None]
    prediction=idisp(sampled[0],sampled[1],AttentionPyramid(sampled[0],sampled[2],sampled[3]),crop,valid,right_spatial_valid=right_valid)
    return prediction,geometry


def roi_truth(disparity,instance,noc,values,geometry,delta_cx=0.):
    xy,_=grid_centres(geometry)
    height,width=disparity.shape
    grid=xy/xy.new_tensor([width,height])*2-1
    truth=F.grid_sample(disparity[None,None].expand(len(values),-1,-1,-1),grid,mode='nearest',align_corners=False)[:,0]
    foreground=torch.stack([instance==value for value in values]).float()
    foreground=F.grid_sample(foreground[:,None],grid,mode='nearest',align_corners=False)[:,0]>.5
    nonoccluded=F.grid_sample((noc>0)[None,None].float().expand(len(values),-1,-1,-1),grid,mode='nearest',align_corners=False)[:,0]>.5
    right_x=xy[...,0]-truth
    valid=foreground&nonoccluded&torch.isfinite(truth)&(truth>delta_cx)&(right_x>=0)&(right_x<width)
    return truth,valid,gt_search_support(truth,geometry,16)
