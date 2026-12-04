import pytest
from lightbackbone_stereo_yolo.foreground.speed_loading import check_bundle

def test_reject_wrong_arch_parent_steps_and_detector():
    b=dict(arch_id='neck-lite-v1',effective_steps=500,parent_sha256='813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f',
        frontend_sha256='b'*64,reference_sha256='c'*64,frozen_detector_hash='d'*64)
    assert check_bundle(b,'b'*64,'c'*64,'d'*64)=='lite'
    for key,value in [('arch_id','unknown'),('effective_steps',2001),('parent_sha256','x'),('frozen_detector_hash','x')]:
        bad=dict(b);bad[key]=value
        with pytest.raises(ValueError):check_bundle(bad,'b'*64,'c'*64,'d'*64)

