"""Explicit frozen split of the pinned YOLO26n-seg graph; no feature hooks."""
from __future__ import annotations
import hashlib
import torch
from torch import nn


def state_digest(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class SharedDetectionEncoder(nn.Module):
    feature_nodes = ((2, 's4'), (4, 's8'), (6, 's16'), (10, 's32'))

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        if len(detector.model) != 24 or type(detector.model[-1]).__name__ != 'Segment26':
            raise ValueError('requires pinned complete YOLO26n-seg graph')
        if not detector.model[-1].end2end:
            raise ValueError('one-to-one head required')
        for parameter in detector.parameters():
            parameter.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        self.detector.eval()
        return self

    @staticmethod
    def _input(module, current, saved):
        source = module.f
        if source == -1:
            return current
        if isinstance(source, int):
            return saved[source]
        return [current if index == -1 else saved[index] for index in source]

    def _backbone(self, image):
        saved = []
        current = image
        for module in self.detector.model[:11]:
            current = module(self._input(module, current, saved))
            saved.append(current)
        features = {name: saved[index] for index, name in self.feature_nodes}
        return current, saved, features

    @torch.no_grad()
    def forward_left(self, image):
        current, saved, features = self._backbone(image)
        for module in self.detector.model[11:]:
            current = module(self._input(module, current, saved))
            saved.append(current)
        return current, features

    @torch.no_grad()
    def forward_right(self, image):
        return self._backbone(image)[2]

    def node_manifest(self, features):
        return [dict(path=f'model.{index}', stride=int(name[1:]), channels=features[name].shape[1],
                     shape=list(features[name].shape)) for index, name in self.feature_nodes]
