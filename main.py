"""Main PyCharm entrypoint to generate data, train the PyTorch model, and plot results."""

import argparse
from pathlib import Path
import sys

# Ensure `src/` is importable when running `main.py` directly from PyCharm or CLI.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_gravity.dataset import prepare_splits  # noqa: E402
from anti_gravity.physics import AntiGravityConfig, generate_dataset  # noqa: E402
from anti_gravity.train import TrainConfig, train_model  # noqa: E402
from anti_gravity.visualize import (  # noqa: E402
    plot_acceleration_profile,
    plot_phase_and_parity,
    plot_predicted_vs_actual,
    plot_training_curves,
    plot_zone_confusion_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch NN on synthetic anti-gravity trajectories."
    )
    parser.add_argument("--trajectories", type=int, default=1500, help="Number of synthetic trajectories.")
    parser.add_argument("--t-max", type=float, default=6.0, help="Simulation duration in seconds.")
    parser.add_argument("--steps", type=int, default=81, help="Time steps per trajectory.")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=1024, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots to outputs/ without opening interactive Matplotlib windows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    show_plots = not args.no_show
    if not show_plots:
        import matplotlib

        matplotlib.use("Agg")
    outputs_dir = PROJECT_ROOT / "outputs"
    artifacts_dir = PROJECT_ROOT / "artifacts"

    physics_cfg = AntiGravityConfig()
    print("Generating synthetic anti-gravity trajectory dataset with NumPy (RK4)...")
    raw_data = generate_dataset(
        num_trajectories=args.trajectories,
        t_max=args.t_max,
        num_steps=args.steps,
        config=physics_cfg,
        seed=args.seed,
    )

    split = prepare_splits(raw_data, train_frac=0.70, val_frac=0.15, seed=args.seed)
    print(
        f"Prepared trajectory splits -> "
        f"Train samples: {len(split.train_x):,}, "
        f"Val samples: {len(split.val_x):,}, "
        f"Test samples: {len(split.test_x):,}"
    )

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    checkpoint_path = artifacts_dir / "trajectory_model.pt"
    model, history, metrics, device = train_model(
        split,
        train_cfg=train_cfg,
        checkpoint_path=checkpoint_path,
    )

    print("\n=== Unseen Test Set Evaluation ===")
    print(f"Scaled MSE Loss : {metrics['test_mse_scaled']:.6f}")
    print(f"Position MSE    : {metrics['pos_mse_m2']:.6f} m^2  (RMSE: {metrics['pos_rmse_m']:.4f} m, MAE: {metrics['pos_mae_m']:.4f} m)")
    print(f"Velocity MSE    : {metrics['vel_mse_m2_s2']:.6f} (m/s)^2 (RMSE: {metrics['vel_rmse_m_s']:.4f} m/s, MAE: {metrics['vel_mae_m_s']:.4f} m/s)")

    plot_acceleration_profile(
        physics_cfg,
        output_path=outputs_dir / "acceleration_profile.png",
        show=show_plots,
    )
    plot_training_curves(
        history,
        output_path=outputs_dir / "training_curves.png",
        show=show_plots,
    )
    plot_predicted_vs_actual(
        model,
        split,
        physics_cfg,
        device=device,
        output_path=outputs_dir / "predicted_vs_actual_trajectories.png",
        num_examples=4,
        show=show_plots,
    )
    plot_phase_and_parity(
        model,
        split,
        device=device,
        output_path=outputs_dir / "phase_portrait_and_errors.png",
        show=show_plots,
    )
    plot_zone_confusion_matrix(
        model,
        split,
        physics_cfg,
        device=device,
        output_path=outputs_dir / "zone_confusion_matrix.png",
        show=show_plots,
    )
    print(f"\nSaved model checkpoint to: {checkpoint_path}")
    print(f"Saved diagnostic plots to: {outputs_dir}")


if __name__ == "__main__":
    main()
