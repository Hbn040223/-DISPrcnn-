import torch
from lightbackbone_stereo_yolo.foreground.rgb_transfer import prepare_stereo_inputs


def test_right_only_preparation_preserves_normalization_and_does_not_touch_left():
    # Invalid left input would fail if the supposedly unused view is still prepared.
    right=torch.tensor([[[0,255]],[[128,255]],[[64,0]]],dtype=torch.uint8)
    left_out,right_out=prepare_stereo_inputs(None,right,{'mean':(0.,)*3,'std':(1.,)*3},torch.device('cpu'),right_only=True)
    assert left_out is None
    torch.testing.assert_close(right_out,torch.tensor([[[[0.,1.]],[[.5019608,1.]],[[.2509804,0.]]]]),atol=1e-7,rtol=0)


def test_both_views_still_apply_legacy_channel_normalization():
    rgb=torch.full((3,1,1),255,dtype=torch.uint8)
    left,right=prepare_stereo_inputs(rgb,rgb,{'mean':(.5,.25,0.),'std':(.5,.25,1.)},torch.device('cpu'))
    assert left.flatten().tolist()==[1.,3.,1.]
    assert torch.equal(left,right)
