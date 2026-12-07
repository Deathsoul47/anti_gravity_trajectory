"""Run inference on custom initial conditions (y0, v0) using the trained model."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_gravity.dataset import StandardScaler  # noqa: E402
from anti_gravity.model import TrajectoryNet, predict_trajectory  # noqa: E402
from anti_gravity.physics import AntiGravityConfig, simulate_trajectory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict vertical position and velocity for a sample (y0, v0)."
    )
    parser.add_argument("--y0", type=float, default=None, help="Initial position in meters (e.g. 6.5).")
    parser.add_argument("--v0", type=float, default=None, help="Initial velocity in m/s (e.g. 4.0).")
    parser.add_argument("--t-max", type=float, default=6.0, help="Duration in seconds (default: 6.0).")
    parser.add_argument("--steps", type=int, default=81, help="Number of time steps (default: 81).")
    parser.add_argument("--no-show", action="store_true", help="Do not open Matplotlib plot window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    y0 = args.y0 if args.y0 is not None else float(input("Enter initial position y0 in meters (e.g. 6.5): "))
    v0 = args.v0 if args.v0 is not None else float(input("Enter initial velocity v0 in m/s (e.g. 4.0): "))

    ckpt_path = PROJECT_ROOT / "artifacts" / "trajectory_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found at {ckpt_path}. Run main.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["train_config"]

    model = TrajectoryNet(
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        num_time_freqs=cfg.num_time_freqs,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    x_scaler = StandardScaler(mean=ckpt["x_mean"], std=ckpt["x_std"])
    y_scaler = StandardScaler(mean=ckpt["y_mean"], std=ckpt["y_std"])

    t_eval = np.linspace(0.0, args.t_max, args.steps, dtype=np.float64)
    y_pred, v_pred = predict_trajectory(model, y0, v0, t_eval, x_scaler, y_scaler, device)
    y_true, v_true = simulate_trajectory(y0, v0, t_eval, config=AntiGravityConfig())

    print(f"\nSample Input -> y0 = {y0:.2f} m, v0 = {v0:.2f} m/s")
    print(f"{'t (s)':>7} | {'Actual y (m)':>12} | {'Pred y (m)':>11} | {'Actual v (m/s)':>14} | {'Pred v (m/s)':>13}")
    print("-" * 69)
    for i in range(0, len(t_eval), max(1, len(t_eval) // 10)):
        print(
            f"{t_eval[i]:7.2f} | {y_true[i]:12.3f} | {y_pred[i]:11.3f} | "
            f"{v_true[i]:14.3f} | {v_pred[i]:13.3f}"
        )

    pos_rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    vel_rmse = float(np.sqrt(np.mean((v_pred - v_true) ** 2)))
    print(f"\nTrajectory RMSE -> Position: {pos_rmse:.4f} m | Velocity: {vel_rmse:.4f} m/s")

    if not args.no_show:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
        ax1.plot(t_eval, y_true, label="Actual (RK4)", color="#0f172a", linewidth=2.2)
        ax1.plot(t_eval, y_pred, label="Predicted (PyTorch NN)", color="#ef4444", linestyle="--", linewidth=2.0)
        ax1.set_title(f"Position y(t) | y0={y0:.2f} m, v0={v0:.2f} m/s")
        ax1.set_xlabel("Time t (s)")
        ax1.set_ylabel("Position y (m)")
        ax1.grid(True, alpha=0.25)
        ax1.legend()

        ax2.plot(t_eval, v_true, label="Actual (RK4)", color="#0f172a", linewidth=2.2)
        ax2.plot(t_eval, v_pred, label="Predicted (PyTorch NN)", color="#2563eb", linestyle="--", linewidth=2.0)
        ax2.set_title(f"Velocity v(t) | Pos RMSE={pos_rmse:.3f} m, Vel RMSE={vel_rmse:.3f} m/s")
        ax2.set_xlabel("Time t (s)")
        ax2.set_ylabel("Velocity v (m/s)")
        ax2.grid(True, alpha=0.25)
        ax2.legend()

        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
