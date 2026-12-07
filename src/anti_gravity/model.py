"""PyTorch neural network architecture for vertical trajectory prediction."""

import math
import numpy as np
import torch
from torch import nn

from .dataset import StandardScaler


class ResidualBlock(nn.Module):
    """Two-layer residual MLP block with SiLU activations."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TrajectoryNet(nn.Module):
    """Predicts standardized (y(t), v(t)) from standardized (y0, v0, t)."""

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 3, num_time_freqs: int = 4) -> None:
        super().__init__()
        self.num_time_freqs = num_time_freqs
        # 3 standardized base inputs (y0, v0, t) + 2 * num_time_freqs sinusoidal time features
        in_dim = 3 + 2 * num_time_freqs

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, 2)

    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        t_norm = x[:, 2:3]
        time_features = [x]
        for k in range(1, self.num_time_freqs + 1):
            angle = k * math.pi * t_norm
            time_features.append(torch.sin(angle))
            time_features.append(torch.cos(angle))
        return torch.cat(time_features, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self._encode_features(x)
        h = self.input_proj(features)
        h = self.blocks(h)
        return self.head(h)


@torch.no_grad()
def predict_trajectory(
    model: TrajectoryNet,
    y0: float,
    v0: float,
    t_eval: np.ndarray,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict an entire vertical trajectory (y(t), v(t)) in physical units."""
    model.eval()
    n_steps = len(t_eval)
    raw_x = np.column_stack(
        [
            np.full(n_steps, y0, dtype=np.float32),
            np.full(n_steps, v0, dtype=np.float32),
            t_eval.astype(np.float32),
        ]
    )
    scaled_x = torch.from_numpy(x_scaler.transform(raw_x)).to(device)
    pred_scaled = model(scaled_x)
    pred_phys = y_scaler.inverse_transform_tensor(pred_scaled).cpu().numpy()
    return pred_phys[:, 0], pred_phys[:, 1]
