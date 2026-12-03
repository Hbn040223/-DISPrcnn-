"""Dense control must deliver only physical instance foreground, without a 10m pixel cut."""
from time import perf_counter
import torch
from lightbackbone_stereo_yolo.foreground.contracts import StereoFrame,ImageGeometry,RectifiedCalibration
from lightbackbone_stereo_yolo.foreground.official_frontend import InstanceCandidates,CompactMask
from lightbackbone_stereo_yolo.foreground.dense_control import dense_foreground_result


def case(empty=False):
    geometry=ImageGeometry((4,8),(4,8),(1.,1.),(0.,0.))
    frame=StereoFrame('f',torch.zeros(3,4,8,dtype=torch.uint8),torch.zeros(3,4,8,dtype=torch.uint8),
        RectifiedCalibration(100.),perf_counter(),geometry)
    mask=CompactMask(torch.zeros(4,8,dtype=torch.bool) if empty else torch.ones(4,8,dtype=torch.bool),(0,0,8,4),geometry)
    candidates=InstanceCandidates('f','a'*64,torch.tensor([7]),torch.tensor([[0.,0.,8.,4.]]),torch.tensor([.9]),torch.tensor([2]),('vehicle',),(mask,),{})
    return frame,candidates


def test_dense_result_preserves_far_pixels_and_marks_out_of_right_fov_invalid():
    frame,candidates=case()
    disparity=torch.full((4,8),2.) # Z=50m is retained because far rejection is off.
    disparity[0,6]=float('nan')
    result=dense_foreground_result(frame,candidates,disparity,{'dense':'b'*64})
    assert result.frame_status=='complete' and result.instance_ids==(7,)
    assert not result.foreground_valid[0,:,:2].any()
    assert result.foreground_valid[0,1:,2:].all()
    assert not result.foreground_valid[0,0,6]
    assert result.disparity_raw_px[0,1,7]==2.
    assert not result.free_space_inference


def test_missing_dense_foreground_is_explicit_failure_with_known_identity():
    frame,candidates=case(empty=True)
    result=dense_foreground_result(frame,candidates,torch.full((4,8),2.),{'dense':'b'*64})
    assert result.known_instance_ids==(7,)
    assert result.failed_instance_ids==(7,) and result.instance_ids==()
