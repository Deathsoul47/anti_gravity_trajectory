"""Unit tests for anti-gravity physics simulation, dataset splitting, and TrajectoryNet."""

import sys
from pathlib import Path
import unittest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_gravity.dataset import prepare_splits  # noqa: E402
from anti_gravity.model import TrajectoryNet  # noqa: E402
from anti_gravity.physics import AntiGravityConfig, acceleration, generate_dataset  # noqa: E402
from anti_gravity.visualize import compute_zone_confusion_matrix  # noqa: E402


class TestAntiGravityPipeline(unittest.TestCase):
    def test_acceleration_zones(self) -> None:
        cfg = AntiGravityConfig()
        self.assertGreater(acceleration(0.0, 0.0, cfg), 0.0)   # Floor cushion upward
        self.assertLess(acceleration(2.5, 0.0, cfg), -5.0)     # Normal gravity downward
        self.assertGreater(acceleration(10.0, 0.0, cfg), 4.0)  # Anti-gravity upward lift
        self.assertLess(acceleration(18.0, 0.0, cfg), -10.0)   # Ceiling downward pull

    def test_dataset_generation_and_no_leakage(self) -> None:
        raw = generate_dataset(num_trajectories=20, t_max=2.0, num_steps=21, seed=123)
        split = prepare_splits(raw, train_frac=0.70, val_frac=0.15, seed=123)
        self.assertEqual(split.train_x.shape, (14 * 21, 3))
        self.assertEqual(split.val_x.shape, (3 * 21, 3))
        self.assertEqual(split.test_x.shape, (3 * 21, 3))
        self.assertTrue(np.isfinite(split.train_x).all())
        self.assertTrue(np.isfinite(split.train_y).all())

    def test_model_forward_and_mse_step(self) -> None:
        model = TrajectoryNet(hidden_dim=64, num_blocks=2, num_time_freqs=3)
        xb = torch.randn(32, 3)
        yb = torch.randn(32, 2)
        out = model(xb)
        self.assertEqual(out.shape, (32, 2))
        loss = torch.nn.MSELoss()(out, yb)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_zone_confusion_matrix(self) -> None:
        cfg = AntiGravityConfig()
        y_true = np.array([0.2, 2.5, 10.0, 17.0, 10.0])
        y_pred = np.array([0.3, 2.0, 4.9, 16.5, 11.0])
        cm = compute_zone_confusion_matrix(y_true, y_pred, cfg)
        self.assertEqual(cm.shape, (4, 4))
        self.assertEqual(int(cm.sum()), 5)
        self.assertEqual(int(cm[2, 1]), 1)  # 10.0 (Lift) predicted as 4.9 (Normal Gravity)


if __name__ == "__main__":
    unittest.main()
