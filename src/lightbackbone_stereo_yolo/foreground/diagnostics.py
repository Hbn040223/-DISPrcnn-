"""Offline stage accounting and signed error; never a runtime acceptance threshold."""
import torch


def parse_kitti_mapping(text):
    result=[]
    for line in text.splitlines():
        if not line.strip():result.append(None);continue
        date,drive,frame=line.split()
        if not drive.startswith(date+'_drive_') or not drive.endswith('_sync'):
            raise ValueError('invalid official drive mapping')
        result.append(dict(date=date,drive=drive,raw_frame=int(frame)))
    return result


def missing_partition(gt,found,raw_mask,grid_mask,delivered,*,localized=True):
    if any(x.shape!=gt.shape or x.dtype!=torch.bool for x in (raw_mask,grid_mask,delivered)):
        raise ValueError('aligned boolean stage masks required')
    delivered=delivered&gt
    missing=gt&~delivered
    none=missing if not found else torch.zeros_like(gt)
    raw=missing&~none&~raw_mask
    no_window=missing&~none&raw_mask if not localized else torch.zeros_like(gt)
    resampled=missing&~none&~no_window&raw_mask&~grid_mask
    matching=missing&~none&~no_window&raw_mask&grid_mask
    return dict(gt=int(gt.sum()),delivered=int(delivered.sum()),no_candidate=int(none.sum()),
        raw_mask_missing=int(raw.sum()),no_local_window=int(no_window.sum()),mask_resampling_missing=int(resampled.sum()),
        matching_or_physical_missing=int(matching.sum()),delivered_outside_raw_mask=int((delivered&~raw_mask).sum()))


def error_summary(prediction,truth,valid):
    selected=valid&torch.isfinite(prediction)&torch.isfinite(truth)
    signed=(prediction-truth)[selected].double();absolute=signed.abs()
    if not len(absolute):return dict(pixels=0,epe=None,signed_mean=None,signed_median=None,p95_abs=None,d1=None)
    bad=(absolute>3)&(absolute>.05*truth[selected].abs())
    return dict(pixels=len(absolute),epe=float(absolute.mean()),signed_mean=float(signed.mean()),
        signed_median=float(signed.quantile(.5)),p95_abs=float(absolute.quantile(.95)),d1=float(bad.double().mean()))
