"""Repair training must change only the requested deployed predictor."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from lightbackbone_stereo_yolo.model import StereoYoloLocalModel
from lightbackbone_stereo_yolo.stereo_yolo26 import StereoYOLO26PanHead


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, 1)

    def forward(self, left, right):
        l, r = self.projection(left), self.projection(right)
        return SimpleNamespace(
            p3_left=nn.functional.avg_pool2d(l, 8), p3_right=nn.functional.avg_pool2d(r, 8),
            p4_left=nn.functional.avg_pool2d(l, 16), p4_right=nn.functional.avg_pool2d(r, 16),
            c5_left=nn.functional.avg_pool2d(l, 32), c5_right=nn.functional.avg_pool2d(r, 32),
        )


class DetectorRepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        path = ROOT / "scripts" / "train_detector_repair.py"
        cls.runner = None
        if path.exists():
            spec = importlib.util.spec_from_file_location("detector_repair", path)
            cls.runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.runner)

    def test_box_stage_preserves_scores_and_updates_signed_box_predictor(self):
        self.assertIsNotNone(self.runner)
        torch.manual_seed(17)
        model = StereoYoloLocalModel(Encoder(), StereoYOLO26PanHead(8, 2, one_to_one=True), nn.Identity(),
                                    detector_variant="stereo_yolo26_pan")
        before = deepcopy(model.state_dict())
        config = self.runner.configure_stage(model, {}, "right-box", right_iou_weight=1.)
        self.assertEqual(config["right_offset_mode"], "signed")
        self.assertEqual(config["right_iou_weight"], 1.)
        sample = {"left": torch.rand(3, 64, 64), "right": torch.rand(3, 64, 64),
                  "boxes6": torch.tensor([[4., 4., 36., 36., 0., 32.]]), "classes": torch.tensor([1])}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=.5)
        result = self.runner.repair_step(model, sample, optimizer, config, torch.device("cpu"))
        changed = [name for name, value in model.state_dict().items() if not torch.equal(value, before[name])]
        self.assertTrue(result["updated"])
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith("detector.one_to_one_levels.") and ".boxes.1." in name
                            for name in changed), changed)
        for name in changed:
            torch.testing.assert_close(model.state_dict()[name][:4], before[name][:4], atol=0, rtol=0)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    def test_quality_stage_uses_joint_iou_and_preserves_boxes_and_features(self):
        self.assertIsNotNone(self.runner)
        torch.manual_seed(2)
        model = StereoYoloLocalModel(Encoder(), StereoYOLO26PanHead(8, 2, one_to_one=True), nn.Identity(),
                                    detector_variant="stereo_yolo26_pan")
        before = deepcopy(model.state_dict())
        config = self.runner.configure_stage(model, {"right_offset_mode": "signed"}, "quality", rank_weight=.1)
        self.assertEqual(config["one_to_one_score_target"], "joint_iou")
        self.assertEqual(config["one_to_one_rank_weight"], .1)
        self.assertEqual(config["right_offset_mode"], "signed")
        sample = {"left": torch.rand(3, 64, 64), "right": torch.rand(3, 64, 64),
                  "boxes6": torch.tensor([[4., 4., 36., 36., 0., 32.]]), "classes": torch.tensor([1])}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        self.runner.repair_step(model, sample, optimizer, config, torch.device("cpu"))
        changed = [name for name, value in model.state_dict().items() if not torch.equal(value, before[name])]
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith("detector.one_to_one_levels.") and ".objectness." in name
                            for name in changed), changed)

    def test_decoded_quality_calibration_runs_through_the_frozen_deployed_head(self):
        self.assertIsNotNone(self.runner)
        torch.manual_seed(2)
        model = StereoYoloLocalModel(Encoder(), StereoYOLO26PanHead(8, 2, one_to_one=True), nn.Identity(),
                                    detector_variant="stereo_yolo26_pan")
        before = deepcopy(model.state_dict())
        config = self.runner.configure_stage(model, {}, "quality", quality_targets="decoded")
        sample = {"left": torch.rand(3, 64, 64), "right": torch.rand(3, 64, 64),
                  "boxes6": torch.tensor([[4., 4., 36., 36., 0., 32.]]), "classes": torch.tensor([1])}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        result = self.runner.repair_step(model, sample, optimizer, config, torch.device("cpu"))
        self.assertTrue(result["updated"])
        self.assertIn("quality_positive_pairs", result)
        changed = [name for name, value in model.state_dict().items() if not torch.equal(value, before[name])]
        self.assertTrue(changed)
        self.assertTrue(all(".objectness." in name for name in changed), changed)

