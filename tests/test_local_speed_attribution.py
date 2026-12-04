import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
from test_foreground_stereo_local_pipeline import fixture
from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline
from lightbackbone_stereo_yolo.foreground.mask_batch import sample_candidate_masks
from lightbackbone_stereo_yolo.foreground.speed_attribution import attribute_frame

def test_scoped_timing_restores_real_pipeline_and_does_not_change_output():
    encoder,head,frame,candidates=fixture()
    route=LocalForegroundPipeline(encoder,head,dict(mean=(.5,)*3,std=(1.,)*3),{'ref':'a'*64},torch.device('cpu'),lambda f:candidates)
    route.mask_sampler=sample_candidate_masks
    reference=route.run(frame)
    original=route.encoder.forward
    report=attribute_frame(route,frame)
    result=route.run(frame)
    assert route.encoder.forward==original
    assert report['frame_status']=='complete'
    assert report['service_ms']>=sum(report['buckets'].values())
    assert torch.equal(reference.disparity_raw_px,result.disparity_raw_px)
