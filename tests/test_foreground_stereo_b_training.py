"""Real projections and optimizer: catches frozen graph drift and empty-step counting."""
import torch
from lightbackbone_stereo_yolo.foreground.stereo_neck import StereoNeck, supervised_update


def test_neck_gets_gradients_without_mutating_frozen_features():
    torch.manual_seed(17)
    neck = StereoNeck()
    features = {'s4': torch.rand(2,64,16,24), 's8': torch.rand(2,128,8,12),
                's16': torch.rand(2,128,4,6), 's32': torch.rand(2,256,2,3)}
    before = {k:v.clone() for k,v in features.items()}
    output = neck(features)
    assert output.shape == (2,96,16,24)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in neck.parameters())
    assert sum(float(p.grad.abs().sum()) for p in neck.parameters()) > 0
    assert all(torch.equal(features[k], v) for k,v in before.items())


def test_empty_supervision_never_steps_or_creates_adam_state():
    parameter = torch.nn.Parameter(torch.tensor([3.]))
    optimizer = torch.optim.AdamW([parameter], lr=.1, weight_decay=.1)
    result = supervised_update(parameter * 2, torch.tensor([0.]), torch.tensor([False]), optimizer, [parameter])
    assert result is None
    assert parameter.item() == 3.
    assert not optimizer.state
    result = supervised_update(parameter * 2, torch.tensor([0.]), torch.tensor([True]), optimizer, [parameter])
    assert result['pixels'] == 1
    assert parameter.item() < 3.
    assert optimizer.state[parameter]['step'] == 1


def test_actual_local_aggregation_backpropagates_into_b_neck_in_original_pixel_units():
    from lightbackbone_stereo_yolo.foreground.b_training import predict_rois,roi_truth
    from lightbackbone_stereo_yolo.local_disparity import RegularizedIDispHead
    torch.set_num_threads(2);torch.manual_seed(17)
    neck=StereoNeck()
    head=RegularizedIDispHead(96,16,cost_backend='bmm')
    def frozen():
        return dict(s4=torch.rand(1,64,16,32),s8=torch.rand(1,128,8,16),
                    s16=torch.rand(1,128,4,8),s32=torch.rand(1,256,2,4))
    left,right=frozen(),frozen()
    prediction,geometry=predict_rois(neck,head,left,right,torch.tensor([[32.,8.,100.,56.]]),torch.tensor([10.]),(64,128))
    truth,valid,support=roi_truth(torch.full((64,128),10.),torch.ones(64,128,dtype=torch.long),
                                  torch.ones(64,128),[1],geometry)
    assert torch.equal(truth[valid],torch.full_like(truth[valid],10.))
    assert support[valid].all()
    optimizer=torch.optim.AdamW(tuple(neck.parameters())+tuple(head.parameters()),lr=1e-4)
    update=supervised_update(prediction.absolute,truth,valid,optimizer,tuple(neck.parameters())+tuple(head.parameters()))
    assert update['pixels']>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in neck.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())
