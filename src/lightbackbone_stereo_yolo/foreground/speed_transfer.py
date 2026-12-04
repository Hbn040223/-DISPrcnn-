"""Transfer bytes, then recover exactly the CPU-defined normalized values."""
import torch
from .rgb_transfer import prepare_stereo_inputs

class LookupStereoPreparation:
    def __init__(self,normalization,device):
        if torch.get_default_dtype()!=torch.float32:raise ValueError('FP32 normalization required')
        self.device=torch.device(device)
        self.mean=tuple(normalization['mean']);self.std=tuple(normalization['std'])
        values=torch.arange(256,dtype=torch.float32)[None]/255.
        table=(values-torch.tensor(self.mean)[:,None])/torch.tensor(self.std)[:,None]
        self.table=table.to(self.device)
        self.ready=None
        if self.device.type=='cuda':
            self.ready=torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(self.device))

    def __call__(self,left,right,normalization,device,*,right_only=False):
        if tuple(normalization['mean'])!=self.mean or tuple(normalization['std'])!=self.std or torch.device(device)!=self.device:
            raise ValueError('preparation constants/device differ')
        images=[right] if right_only else [left,right]
        if any(x.dtype!=torch.uint8 or (not x.is_contiguous() and x.stride(0)!=1) for x in images):
            return prepare_stereo_inputs(left,right,normalization,device,right_only=right_only)
        if self.ready is not None:torch.cuda.current_stream(self.device).wait_event(self.ready)
        def convert(image):
            h,w=image.shape[-2:]
            indices=image.to(self.device).long().reshape(3,-1)
            result=self.table.gather(1,indices).reshape(1,3,h,w)
            if image.stride(0)==1:result=result.contiguous(memory_format=torch.channels_last)
            return result[0][None]
        return (None if right_only else convert(left)),convert(right)
