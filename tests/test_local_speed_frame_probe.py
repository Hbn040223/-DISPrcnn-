import pytest
import torch
from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output,compare_snapshots

def test_output_is_new_task_run_only(tmp_path):
    root=tmp_path/'new'
    expected=root/'outputs/local-speed-20261204/run1'
    assert checked_output(root,expected)==expected.resolve()
    with pytest.raises(ValueError): checked_output(root,root/'outputs/local-speed-20261204')
    with pytest.raises(ValueError): checked_output(root,tmp_path/'old/run1')

def test_redirected_namespace_rejected(tmp_path):
    root=tmp_path/'new'
    (root/'outputs').mkdir(parents=True)
    old=tmp_path/'old'
    old.mkdir()
    try: (root/'outputs/local-speed-20261204').symlink_to(old,target_is_directory=True)
    except OSError: pytest.skip('symlink privilege unavailable')
    with pytest.raises(ValueError): checked_output(root,root/'outputs/local-speed-20261204/run1')

def test_parity_includes_unmatched_instances_and_geometry():
    a={'ids':[1,2],'disparity':torch.ones(2,56,56),'windows':torch.ones(2,5)}
    b={k:v.clone() if torch.is_tensor(v) else list(v) for k,v in a.items()}
    assert compare_snapshots(a,b)['exact']
    b['ids']=[1]
    assert not compare_snapshots(a,b)['exact']
    b['ids']=[1,2]
    b['windows'][0,0]+=1
    assert not compare_snapshots(a,b)['exact']
    b['disparity']=b['disparity'][:1]
    assert not compare_snapshots(a,b)['exact']
