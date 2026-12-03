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
