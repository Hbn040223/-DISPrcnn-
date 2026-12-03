"""Trainable stereo adaptation only; the detection graph is permanently frozen."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class StereoNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(c,96,1,bias=False) for c in (64,128,128)])
        self.refine = nn.Sequential(nn.GroupNorm(8,96), nn.SiLU(inplace=False),
                                    nn.Conv2d(96,96,3,padding=1,bias=False), nn.GroupNorm(8,96), nn.SiLU(inplace=False))

    def forward(self, features):
        shape = features['s4'].shape[-2:]
        values = [projection(features[key]) for projection,key in zip(self.projections, ('s4','s8','s16'))]
        values = [F.interpolate(x,size=shape,mode='bilinear',align_corners=False) if x.shape[-2:] != shape else x for x in values]
        return self.refine((values[0] + values[1] + values[2]) / 3.)


def supervised_update(prediction, truth, valid, optimizer, parameters, *, clip=10.):
    parameters = tuple(parameters)
    optimizer.zero_grad(set_to_none=True)
    valid = valid.bool() & torch.isfinite(truth)
    if not valid.any():
        return None
    if not torch.isfinite(prediction[valid]).all():
        raise RuntimeError('nonfinite supervised disparity')
    loss = F.smooth_l1_loss(prediction[valid], truth[valid])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters,clip,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()), pixels=int(valid.sum()), grad_norm=float(norm))
