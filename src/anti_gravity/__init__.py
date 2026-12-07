"""Anti-gravity vertical trajectory prediction package."""

from .physics import AntiGravityConfig, acceleration, generate_dataset, simulate_trajectory
from .model import TrajectoryNet, predict_trajectory

__all__ = [
    "AntiGravityConfig",
    "TrajectoryNet",
    "acceleration",
    "generate_dataset",
    "predict_trajectory",
    "simulate_trajectory",
]
