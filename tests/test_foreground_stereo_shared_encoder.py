"""Real pinned graph: catches skip-dependency loss, right head execution and BN drift."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from lightbackbone_stereo_yolo.foreground.shared_encoder import SharedDetectionEncoder


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from tensors(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)


@pytest.fixture(scope='module')
def official():
    from ultralytics import YOLO
    path = Path(__file__).resolve().parents[1] / 'outputs/foreground-stereo-route-b-20261203/assets/yolo26n-seg.pt'
    torch.set_num_threads(2)
    model = YOLO(str(path)).model.float().eval()
    # Raw loading defaults to one-to-many in this release; nms=False in
    # official predict explicitly selects this branch before fusion.
    model.model[-1].end2end = True
    return model


def test_split_left_retains_all_raw_detection_and_mask_tensors(official):
    split = SharedDetectionEncoder(deepcopy(official))
    for image in (torch.zeros(1, 3, 64, 96), torch.rand(1, 3, 96, 128)):
        with torch.no_grad():
            expected = list(tensors(official(image)))
            actual, features = split.forward_left(image)
        actual = list(tensors(actual))
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        backbone_only=split.forward_right(image)
        for key in features:
            assert torch.equal(features[key],backbone_only[key]),key
        assert [tuple(x.shape[1:]) for x in features.values()] == [
            (64, image.shape[2] // 4, image.shape[3] // 4),
            (128, image.shape[2] // 8, image.shape[3] // 8),
            (128, image.shape[2] // 16, image.shape[3] // 16),
            (256, image.shape[2] // 32, image.shape[3] // 32)]


def test_right_never_runs_neck_or_head_and_parent_train_keeps_bn_frozen(official):
    split = SharedDetectionEncoder(deepcopy(official))
    before = {k: v.clone() for k, v in split.state_dict().items()}
    def forbidden(*args):
        raise AssertionError('right image executed detection neck/head')
    handle = split.detector.model[11].register_forward_pre_hook(forbidden)
    try:
        split.train()
        right = split.forward_right(torch.rand(1, 3, 64, 96))
        assert len(right) == 4
        assert all(not p.requires_grad for p in split.parameters())
        assert all(not m.training for m in split.detector.modules())
        for key, value in split.state_dict().items():
            assert torch.equal(value, before[key]), key
    finally:
        handle.remove()
