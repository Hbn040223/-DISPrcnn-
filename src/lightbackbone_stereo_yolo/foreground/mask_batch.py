"""One metadata transfer replaces four small synchronous transfers per compact mask."""
import torch
from torch.nn import functional as F
from .local_adapter import grid_centres


def sample_candidate_masks(masks,geometry,*,device=None):
    count=len(masks);device=device or geometry.windows.device
    if len(geometry.windows) not in (1,count):raise ValueError('one shared grid or one grid per mask required')
    if not count:return torch.empty((0,*geometry.grid_hw),device=device,dtype=torch.bool)
    left,_=grid_centres(geometry)
    left=left.to(device=device,dtype=torch.float32)
    if len(left)==1:left=left.expand(count,-1,-1,-1)
    rows=[]
    for mask in masks:
        if mask is None or not mask.values.numel():rows.append([1.,1.,0.,0.,0.,0.,1.,1.,0.,0.]);continue
        g=mask.image_geometry
        rows.append([*g.scale_xy,*g.pad_left_top,*mask.extent_input_xyxy[:2],*mask.values.shape[::-1],*g.original_hw[::-1]])
    metadata=torch.tensor(rows,dtype=torch.float32,device=device)
    observed=((left[...,0]>=0)&(left[...,0]<metadata[:,None,None,8])
              &(left[...,1]>=0)&(left[...,1]<metadata[:,None,None,9]))
    xy=left*metadata[:,None,None,:2]+metadata[:,None,None,2:4]
    xy=xy-metadata[:,None,None,4:6]
    grids=xy/metadata[:,None,None,6:8]*2-1
    values=[]
    for index,mask in enumerate(masks):
        if mask is None or not mask.values.numel():values.append(torch.zeros_like(observed[index]));continue
        source=mask.values.to(device=device)[None,None].float()
        sampled=F.grid_sample(source,grids[index:index+1],mode='nearest',padding_mode='zeros',align_corners=False)[0,0]
        values.append((sampled>.5)&observed[index])
    return torch.stack(values)
