"""Shared left detection encoding, right backbone only, independent stereo adaptation."""
from __future__ import annotations
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from .shared_encoder import SharedDetectionEncoder, state_digest
from .stereo_neck import StereoNeck
from .probes import prepare_official_tensor
from .official_frontend import adapt_official_result
from .preflight import file_sha256
from .local_pipeline import LocalForegroundPipeline
from ..lightstereo_encoder import StereoFeaturePyramid, PaddingMetadata
from ..local_disparity import RegularizedIDispHead


class SharedFrontend:
    def __init__(self, weights, device):
        from ultralytics import YOLO, __version__
        if __version__ != '8.4.225':
            raise ValueError('pinned official version required')
        self.weights_sha256 = file_sha256(weights)
        if self.weights_sha256 != '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f':
            raise ValueError('B must use the same official n-seg reference as A')
        self.device = device
        self.official = YOLO(str(weights))
        self.official.predict(torch.zeros(1,3,64,96,device=device), imgsz=(64,96), device=str(device), nms=False,
            conf=.25,max_det=300,classes=[0,1,2,3,5,7],retina_masks=False,rect=False,save=False,verbose=False)
        self.shared = SharedDetectionEncoder(deepcopy(self.official.predictor.model.model))
        self.pending_left = None

    def __call__(self, frame):
        image, geometry = prepare_official_tensor(frame.left_rgb.permute(1,2,0).cpu().numpy(),'native')
        image = image.to(self.device)
        raw, self.pending_left = self.shared.forward_left(image)
        result = self.official.predictor.postprocess(raw,image,[image[0].permute(1,2,0).cpu().numpy()])[0]
        return adapt_official_result(result,geometry,frame_id=frame.frame_id,weights_sha256=self.weights_sha256)


def stereo_pyramid(neck, left, right, original_hw):
    merged = {key: torch.cat((left[key],right[key]),0) for key in left}
    encoded = neck(merged)
    p2l,p2r = encoded[:1],encoded[1:]
    p3l,p3r = F.avg_pool2d(encoded,2).split(1)
    p4l,p4r = F.avg_pool2d(encoded,4).split(1)
    return StereoFeaturePyramid(p2l,p2r,p3l,p3r,p4l,p4r,left['s32'],right['s32'],
        PaddingMetadata(tuple(original_hw),tuple(x*4 for x in encoded.shape[-2:])))


class SharedStereoEncoder(nn.Module):
    def __init__(self, frontend, neck):
        super().__init__()
        self.neck = neck
        # Frontend owns the frozen detector; avoid registering it twice.
        object.__setattr__(self,'frontend',frontend)

    def forward(self,left,right):
        if self.frontend.pending_left is None:
            raise RuntimeError('left shared encoding must originate from this frame frontend')
        features_left = self.frontend.pending_left
        self.frontend.pending_left = None
        h,w = right.shape[-2:]
        padded = F.pad(right,(0,(-w)%32,0,(-h)%32),value=114./255.)
        features_right = self.frontend.shared.forward_right(padded)
        return stereo_pyramid(self.neck,features_left,features_right,(h,w))


class RouteB(LocalForegroundPipeline):
    @classmethod
    def from_weights(cls, frontend_weights, reference_weights, device, candidate=None, *, grid_size=56):
        frontend = SharedFrontend(frontend_weights,device)
        neck = StereoNeck().to(device)
        idisp = RegularizedIDispHead(96,16,cost_backend='bmm').to(device)
        reference_hash = file_sha256(reference_weights)
        if reference_hash != 'dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095':
            raise ValueError('unapproved iDisp initialization')
        reference = torch.load(reference_weights,map_location='cpu',weights_only=True)
        prefix = 'instance_head.idisp.'
        idisp.load_state_dict({k[len(prefix):]:v for k,v in reference['model'].items() if k.startswith(prefix)},strict=True)
        weights = {'official_frontend':frontend.weights_sha256,'stereo_reference':reference_hash}
        if candidate:
            bundle = torch.load(candidate,map_location='cpu',weights_only=True)
            if (bundle['frontend_sha256'] != frontend.weights_sha256
                    or bundle['reference_sha256'] != reference_hash
                    or bundle['effective_steps'] != 2000
                    or bundle['frozen_detector_hash'] != state_digest(frontend.shared)):
                raise ValueError('candidate provenance, frozen graph or fixed endpoint differs')
            neck.load_state_dict(bundle['neck'],strict=True)
            idisp.load_state_dict(bundle['idisp'],strict=True)
            weights['route_b_candidate'] = file_sha256(candidate)
        idisp.force_fp32_aggregation = True
        return cls(SharedStereoEncoder(frontend,neck),idisp,{'mean':(0.,)*3,'std':(1.,)*3},weights,device,frontend,grid_size=grid_size)
