import torch
from lightbackbone_stereo_yolo.foreground import speed_training as training

def test_validation_schedule_and_budget():
    assert [i for i in range(1,6001) if training.validation_due(i)]==list(range(500,6001,500))
    assert not training.validation_due(0)

def test_lite_receives_real_gradients_and_parent_is_unchanged():
    from lightbackbone_stereo_yolo.foreground.stereo_neck import StereoNeck,supervised_update
    from lightbackbone_stereo_yolo.foreground.speed_candidates import NeckLite
    torch.set_num_threads(2)
    parent=StereoNeck().eval()
    before={k:v.clone() for k,v in parent.state_dict().items()}
    candidate=NeckLite.from_neck(parent).train()
    features={k:torch.randn(2,c,h,w) for k,c,h,w in [('s4',64,16,24),('s8',128,8,12),('s16',128,4,6)]}
    pred=candidate(features)
    opt=torch.optim.AdamW(candidate.parameters(),lr=1e-4)
    assert not opt.state
    result=supervised_update(pred,torch.zeros_like(pred),torch.ones_like(pred,dtype=torch.bool),opt,candidate.parameters())
    assert result['pixels']>0 and opt.state
    assert all(torch.equal(v,before[k]) for k,v in parent.state_dict().items())
