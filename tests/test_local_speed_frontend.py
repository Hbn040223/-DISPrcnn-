from types import SimpleNamespace
import numpy as np
import torch
from lightbackbone_stereo_yolo.foreground.speed_candidates import HostPostprocessFrontend
from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor


def test_host_postprocess_reuses_exact_padded_image_without_reading_device_image(monkeypatch):
    import lightbackbone_stereo_yolo.foreground.official_frontend as adapter
    rgb = np.arange(3*9*17, dtype=np.uint8).reshape(9, 17, 3)
    host, geometry = prepare_official_tensor(rgb, 'native')
    device_image = object()  # deliberately cannot be indexed or copied to host
    raw, cached, result = object(), {'s4': object()}, object()
    seen = {}
    def forward(image):
        assert image is device_image
        return raw, cached
    def postprocess(prediction, image, original):
        assert prediction is raw and image is device_image
        np.testing.assert_array_equal(original[0], host[0].permute(1, 2, 0).numpy())
        return [result]
    def adapt(value, actual_geometry, **kwargs):
        assert value is result and actual_geometry == geometry
        seen.update(kwargs)
        return 'adapted'
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, device: device_image)
    monkeypatch.setattr(adapter, 'adapt_official_result', adapt)
    source = SimpleNamespace(device='device', shared=SimpleNamespace(forward_left=forward),
        official=SimpleNamespace(predictor=SimpleNamespace(postprocess=postprocess)),
        pending_left=None, weights_sha256='a'*64)
    candidate = HostPostprocessFrontend(source)
    frame = SimpleNamespace(left_rgb=torch.from_numpy(rgb).permute(2, 0, 1), frame_id='real-shape-contract')
    assert candidate(frame) == 'adapted'
    assert candidate.pending_left is cached
    assert source.pending_left is None
    assert seen == dict(frame_id=frame.frame_id, weights_sha256='a'*64)
