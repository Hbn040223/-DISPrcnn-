"""Scoped synchronized host attribution. Not normal inference latency."""
from time import perf_counter
import torch

def attribute_frame(route,frame):
    from . import local_pipeline as pipeline
    from . import rgb_transfer as transfer
    sync=(lambda:torch.cuda.synchronize(route.device)) if route.device.type=='cuda' else (lambda:None)
    timers={};restore=[]
    def wrap(obj,name,label):
        original=getattr(obj,name)
        def timed(*args,**kwargs):
            sync();start=perf_counter();value=original(*args,**kwargs);sync()
            timers[label]=timers.get(label,0)+(perf_counter()-start)*1000
            return value
        setattr(obj,name,timed);restore.append((obj,name,original))
    original_front=route.frontend
    class Front:
        def __getattr__(self,name):return getattr(original_front,name)
        def __call__(self,*args,**kwargs):
            sync();start=perf_counter();value=original_front(*args,**kwargs);sync()
            timers['input_left_frontend']=(perf_counter()-start)*1000
            return value
    try:
        route.frontend=Front()
        prep_object=route if hasattr(route,'stereo_input_preparer') else transfer
        prep_name='stereo_input_preparer' if hasattr(route,'stereo_input_preparer') else 'prepare_stereo_inputs'
        for obj,name,label in ((route.encoder,'forward','right_backbone_neck'),(route.idisp,'forward','idisp'),
            (pipeline,'build_coarse_evidence','mask_coarse_roi'),(pipeline,'sample_roi_feature','mask_coarse_roi'),
            (prep_object,prep_name,'right_input_prepare')):
            wrap(obj,name,label)
        if route.mask_sampler is not None:wrap(route,'mask_sampler','mask_coarse_roi')
        sync();start=perf_counter();result=route.run(frame,budget_s=.150);sync()
        total=(perf_counter()-start)*1000
        return dict(service_ms=total,buckets=timers,selection_delivery_unexplained_ms=total-sum(timers.values()),
            frame_id=frame.frame_id,windows=len(route.last_trace.get('window_owner_candidate_indices',[])),
            frame_status=result.frame_status,instrumented=True,normal_latency=False)
    finally:
        route.frontend=original_front
        for obj,name,original in reversed(restore):setattr(obj,name,original)
