"""Opt-in candidates for the isolated experiment; original defaults unchanged."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .stereo_neck import StereoNeck
from ..lightstereo_encoder import PaddingMetadata


class HostPostprocessFrontend:
    """Use the existing exact CPU padded image for postprocess, avoiding D2H.

    Owns its frame cache; frozen detector and predictor are reused read only.
    The enclosing encoder must reference this frontend, not the source object.
    """
    def __init__(self, source):
        self.device = source.device
        self.shared = source.shared
        self.official = source.official
        self.weights_sha256 = source.weights_sha256
        self.pending_left = None

    def __call__(self, frame):
        from .probes import prepare_official_tensor
        from .official_frontend import adapt_official_result
        host, geometry = prepare_official_tensor(frame.left_rgb.permute(1, 2, 0).cpu().numpy(), 'native')
        image = host.to(self.device)
        raw, self.pending_left = self.shared.forward_left(image)
        result = self.official.predictor.postprocess(raw, image, [host[0].permute(1, 2, 0).numpy()])[0]
        return adapt_official_result(result, geometry, frame_id=frame.frame_id, weights_sha256=self.weights_sha256)


@torch.no_grad()
def run_prefix(shared, image):
    current, saved = image, []
    for layer in shared.detector.model[:7]:
        current = layer(shared._input(layer,current,saved))
        saved.append(current)
    return dict(s4=saved[2],s8=saved[4],s16=saved[6])


class NeckLite(StereoNeck):
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(nn.GroupNorm(8,96),nn.SiLU(),
            nn.Conv2d(96,96,3,padding=1,groups=96,bias=False),
            nn.Conv2d(96,96,1,bias=False),nn.GroupNorm(8,96),nn.SiLU())

    @classmethod
    @torch.no_grad()
    def from_neck(cls, original):
        weight = original.refine[2].weight
        result = cls().to(device=weight.device,dtype=weight.dtype)
        result.projections = deepcopy(original.projections)
        result.refine[0] = deepcopy(original.refine[0])
        result.refine[4] = deepcopy(original.refine[3])
        matrix = weight.detach().cpu().double().flatten(2).permute(1,0,2)
        u,s,vh = torch.linalg.svd(matrix,full_matrices=False)
        depthwise = vh[:,0].reshape(96,1,3,3)
        pointwise = (u[:,:,0]*s[:,0,None]).T.reshape(96,96,1,1)
        result.refine[2].weight.copy_(depthwise)
        result.refine[3].weight.copy_(pointwise)
        approximation = pointwise[:,:,0,0,None]*depthwise[:,0].flatten(1)[None]
        result.initialization_report = dict(method='per-input-channel rank1 SVD',
            relative_kernel_error=float((approximation.reshape_as(weight.cpu())-weight.cpu()).norm()/weight.cpu().norm().clamp_min(1e-30)),
            exact_replacement=False)
        result.train(original.training)
        return result


@dataclass(frozen=True)
class MatchingPyramid:
    p2_left: torch.Tensor
    p2_right: torch.Tensor
    p3_left: torch.Tensor
    p4_left: torch.Tensor
    metadata: PaddingMetadata


class TrimmedStereoEncoder(nn.Module):
    def __init__(self, frontend, neck):
        super().__init__()
        object.__setattr__(self,'frontend',frontend)
        self.neck = neck

    def forward(self,left,right):
        cached = self.frontend.pending_left
        self.frontend.pending_left = None
        if cached is None: raise RuntimeError('missing same-frame left encoding')
        h,w = right.shape[-2:]
        right = F.pad(right,(0,(-w)%32,0,(-h)%32),value=114./255.)
        features = run_prefix(self.frontend.shared,right)
        encoded = self.neck({k:torch.cat((cached[k],features[k]),0) for k in ('s4','s8','s16')})
        p2l,p2r = encoded[:1],encoded[1:]
        return MatchingPyramid(p2l,p2r,F.avg_pool2d(p2l,2),F.avg_pool2d(p2l,4),
            PaddingMetadata((h,w),tuple(x*4 for x in p2l.shape[-2:])))
