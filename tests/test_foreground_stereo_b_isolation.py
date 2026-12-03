"""Resolve aliases before allowing B writes, including a sibling named like a run."""
from pathlib import Path
import pytest
from lightbackbone_stereo_yolo.foreground.b_isolation import checked_b_output


def test_b_accepts_own_distinct_run_and_rejects_common_a_and_namespace_root(tmp_path):
    root=tmp_path/'b';root.mkdir()
    valid=root/'outputs/foreground-stereo-route-b-20261203/rb1-001'
    assert checked_b_output(root,valid)==valid.resolve()
    for target in (root/'outputs/foreground-stereo-ab-20261202/new',
                   tmp_path/'a/outputs/foreground-stereo-route-b-20261203/new',
                   root/'outputs/foreground-stereo-route-b-20261203'):
        with pytest.raises(ValueError):checked_b_output(root,target)
