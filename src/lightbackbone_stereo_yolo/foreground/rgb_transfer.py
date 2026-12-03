"""Prepare only the stereo views consumed by the selected encoder."""
import torch


def prepare_stereo_inputs(left,right,normalization,device,*,right_only=False):
    mean=torch.tensor(normalization['mean'])[:,None,None]
    std=torch.tensor(normalization['std'])[:,None,None]
    def convert(image):return ((image.cpu().float()/255.-mean)/std)[None].to(device)
    return (None if right_only else convert(left)),convert(right)
