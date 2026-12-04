"""One native FP32 box/score/class transfer; retain official mask adaptation."""
from types import SimpleNamespace
import torch
from .official_frontend import adapt_official_result
from .speed_candidates import HostPostprocessFrontend

def adapt_cpu_metadata(result,geometry,**kwargs):
    if geometry.scale_xy!=(1.,1.) or geometry.pad_left_top!=(0.,0.) or result.boxes.data.dtype!=torch.float32:
        return adapt_official_result(result,geometry,**kwargs)
    proxy=SimpleNamespace(boxes=SimpleNamespace(data=result.boxes.data.cpu()),masks=result.masks,names=result.names)
    return adapt_official_result(proxy,geometry,**kwargs)

class MetadataFrontend(HostPostprocessFrontend):
    def __call__(self,frame):
        from .probes import prepare_official_tensor
        host,geometry=prepare_official_tensor(frame.left_rgb.permute(1,2,0).cpu().numpy(),'native')
        image=host.to(self.device)
        raw,self.pending_left=self.shared.forward_left(image)
        result=self.official.predictor.postprocess(raw,image,[host[0].permute(1,2,0).numpy()])[0]
        return adapt_cpu_metadata(result,geometry,frame_id=frame.frame_id,weights_sha256=self.weights_sha256)
