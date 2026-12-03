"""Full LightStereo comparison arm; it never updates the local B candidate."""
from time import perf_counter
import torch
from torch.nn import functional as F
from .contracts import FrameForegroundDisparity,RoiGeometry
from .local_adapter import local_matching_validity
from .preflight import file_sha256


def dense_foreground_result(frame,candidates,disparity,weights):
    h,w=frame.image_geometry.original_hw
    if disparity.shape!=(h,w):raise ValueError('dense disparity must be in original-image pixels')
    identities=tuple(candidates.model_instance_ids.cpu().tolist())
    geometry=RoiGeometry(disparity.new_tensor([[0.,0.,0.,w,h]]),(h,w))
    maps=[];valids=[];selected=[];failures={};states={}
    for index,identity in enumerate(identities):
        mask=candidates.masks[index]
        foreground=mask.sample(geometry)[0] if mask is not None else torch.zeros_like(disparity,dtype=torch.bool)
        valid=local_matching_validity(disparity[None],torch.isfinite(disparity)[None],foreground[None],
            geometry,(h,w),frame.rectified_calibration)[0]
        if valid.any():
            selected.append(index);maps.append(disparity.masked_fill(~valid,0));valids.append(valid);states[identity]='delivered'
        else:
            failures[identity]='no_observable_finite_foreground_correspondence';states[identity]='matching_failed'
    count=len(selected)
    values=torch.stack(maps).cpu() if count else torch.empty(0,h,w)
    valid=torch.stack(valids).cpu() if count else torch.empty(0,h,w,dtype=torch.bool)
    return FrameForegroundDisparity(frame_id=frame.frame_id,known_instance_ids=identities,
        processed_instance_ids=identities,pending_instance_ids=(),failed_instance_ids=tuple(failures),
        instance_ids=tuple(identities[i] for i in selected),source_classes=tuple(int(candidates.source_classes[i]) for i in selected),
        target_groups=tuple(candidates.target_groups[i] for i in selected),disparity_raw_px=values,foreground_valid=valid,
        roi_geometry=RoiGeometry(torch.tensor([[0.,0.,0.,float(w),float(h)]]).expand(count,-1).clone(),(h,w)),
        admission_reason={i:'UNCERTAIN' for i in identities},instance_status=states,failure_reasons=failures,
        arrival_time_s=frame.arrival_time_s,finished_time_s=perf_counter(),budget_s=.1,
        protocol_id='full-lightstereo-foreground-control-fp32-v1',weights_hashes=weights)


class DenseControl:
    def __init__(self,frontend,source,weights,device):
        from ..lightstereo_encoder import _register_lightstereo_source
        _register_lightstereo_source(source)
        from stereo.modeling.models.lightstereo.lightstereo import LightStereo
        class Config(dict):
            __getattr__=dict.__getitem__
        self.model=LightStereo(Config(MAX_DISP=192,LEFT_ATT=True,AGGREGATION_BLOCKS=[1,2,4],EXPANSE_RATIO=4)).to(device).eval()
        self.weights_hash=file_sha256(weights)
        if self.weights_hash not in ('3d768e0344c2b8bfacb8f7f27cc647cd338e5ba93ec66d944a9a73fd63ec9b2a',
                                     'e34b6aaa646217d03abcaa4f438dd02404711fe2bcee10eb59a6aff71f2ca02f'):
            raise ValueError('unregistered full LightStereo checkpoint')
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['model_state'],strict=True)
        self.frontend,self.device=frontend,device
        self.last_trace={}

    @torch.inference_mode()
    def run(self,frame):
        candidates=self.frontend(frame)
        h,w=frame.image_geometry.original_hw
        mean=torch.tensor((.485,.456,.406))[:,None,None];std=torch.tensor((.229,.224,.225))[:,None,None]
        images=[F.pad(((x.float()/255.-mean)/std)[None],(0,(-w)%32,0,(-h)%32),mode='replicate').to(self.device)
                for x in (frame.left_rgb,frame.right_rgb)]
        prediction=self.model(dict(left=images[0],right=images[1]))['disp_pred'][0,0,:h,:w]
        result=dense_foreground_result(frame,candidates,prediction,{'full_lightstereo':self.weights_hash,'official_frontend':candidates.weights_sha256})
        self.last_trace=dict(candidates=dict(model_instance_ids=candidates.model_instance_ids.cpu().tolist(),
            boxes_original=candidates.boxes_original.cpu().tolist(),scores=candidates.scores.cpu().tolist(),
            source_classes=candidates.source_classes.cpu().tolist(),target_groups=candidates.target_groups,stage_counts=candidates.stage_counts),
            model_max_disparity=192,far_rejection_enabled=False,padding='replicate bottom/right after normalization, identical A stereo input; differs from upstream eval RightTopPad')
        return result
