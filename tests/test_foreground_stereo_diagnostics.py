import torch
from lightbackbone_stereo_yolo.foreground.diagnostics import missing_partition,error_summary


def test_missing_partition_keeps_all_gt_and_prioritizes_actual_delivery():
    gt=torch.ones(6,dtype=torch.bool)
    raw=torch.tensor([1,1,1,0,0,0],dtype=torch.bool)
    grid=torch.tensor([1,1,0,0,0,1],dtype=torch.bool)
    final=torch.tensor([1,0,0,0,0,1],dtype=torch.bool)
    result=missing_partition(gt,True,raw,grid,final)
    assert result==dict(gt=6,delivered=2,no_candidate=0,raw_mask_missing=2,no_local_window=0,mask_resampling_missing=1,matching_or_physical_missing=1,delivered_outside_raw_mask=1)
    absent=missing_partition(gt,False,torch.zeros_like(gt),torch.zeros_like(gt),torch.zeros_like(gt))
    assert absent['no_candidate']==6 and absent['delivered']==0


def test_localization_failure_is_not_reported_as_mask_resampling_loss():
    gt=torch.ones(2,dtype=torch.bool)
    result=missing_partition(gt,True,gt,~gt,~gt,localized=False)
    assert result['no_local_window']==2 and result['mask_resampling_missing']==0


def test_error_summary_reports_signed_bias_and_excludes_only_invalid_pixels():
    result=error_summary(torch.tensor([3.,2.,float('nan')]),torch.tensor([2.,4.,9.]),torch.tensor([True,True,False]))
    assert result['pixels']==2 and result['epe']==1.5 and result['signed_mean']==-.5
    assert result['d1']==0


def test_official_mapping_preserves_blank_row_frame_identity():
    from lightbackbone_stereo_yolo.foreground.diagnostics import parse_kitti_mapping
    result=parse_kitti_mapping('\n2011_09_26 2011_09_26_drive_0005_sync 0000000010\n\n')
    assert result==[None,dict(date='2011_09_26',drive='2011_09_26_drive_0005_sync',raw_frame=10),None]
