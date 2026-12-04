from dataclasses import replace
from types import SimpleNamespace
import torch
from torch import nn
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from test_foreground_stereo_local_pipeline import fixture
from lightbackbone_stereo_yolo.foreground.local_pipeline import LocalForegroundPipeline

def test_empty_shortcut_clears_frame_cache_without_running_encoder():
    _,head,frame,candidates=fixture()
    empty=replace(candidates,model_instance_ids=torch.empty(0,dtype=torch.long),boxes_original=torch.empty(0,4),
        scores=torch.empty(0),source_classes=torch.empty(0,dtype=torch.long),target_groups=(),masks=())
    route=LocalForegroundPipeline(nn.Identity(),head,dict(mean=(0.,)*3,std=(1.,)*3),{'reference':'a'*64},torch.device('cpu'))
    route.frontend=SimpleNamespace(pending_left={'stale':True})
    route.skip_empty_stereo=True
    result=route.run(frame,candidates=empty)
    assert result.frame_status=='complete' and result.known_instance_ids==()
    assert route.frontend.pending_left is None
    assert 'stereo_preprocess_encoder' not in route.last_trace['stages_ms']

