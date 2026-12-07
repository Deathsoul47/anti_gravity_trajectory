"""Generate and display the altitude-zone confusion matrix from the saved checkpoint."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and plot the altitude-zone confusion matrix on the test split."
    )
    parser.add_argument("--no-show", action="store_true", help="Save PNG without opening plot window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")

    from anti_gravity.dataset import prepare_splits  # noqa: E402
    from anti_gravity.model import TrajectoryNet  # noqa: E402
    from anti_gravity.physics import AntiGravityConfig, generate_dataset  # noqa: E402
    from anti_gravity.visualize import ZONE_LABELS, plot_zone_confusion_matrix  # noqa: E402

    ckpt_path = PROJECT_ROOT / "artifacts" / "trajectory_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run main.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_cfg = ckpt["train_config"]

    physics_cfg = AntiGravityConfig()
    raw_data = generate_dataset(
        num_trajectories=1500,
        t_max=6.0,
        num_steps=81,
        config=physics_cfg,
        seed=train_cfg.seed,
    )
    split = prepare_splits(raw_data, train_frac=0.70, val_frac=0.15, seed=train_cfg.seed)

    model = TrajectoryNet(
        hidden_dim=train_cfg.hidden_dim,
        num_blocks=train_cfg.num_blocks,
        num_time_freqs=train_cfg.num_time_freqs,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    output_path = PROJECT_ROOT / "outputs" / "zone_confusion_matrix.png"
    cm = plot_zone_confusion_matrix(
        model,
        split,
        physics_cfg,
        device=device,
        output_path=output_path,
        show=not args.no_show,
    )

    clean_names = [label.replace("\n", " ") for label in ZONE_LABELS]
    print("\n=== Unseen Test Set Altitude-Zone Confusion Matrix (Rows=Actual, Cols=Predicted) ===")
    header = f"{'Actual \\ Pred':<26} | " + " | ".join(f"{name[:14]:>14}" for name in clean_names)
    print(header)
    print("-" * len(header))
    for i, name in enumerate(clean_names):
        row_str = " | ".join(f"{cm[i, j]:14,}" for j in range(4))
        print(f"{name:<26} | {row_str}")

    acc = (np.trace(cm) / max(int(cm.sum()), 1)) * 100.0
    print(f"\nOverall Zone Accuracy: {acc:.2f}% ({int(np.trace(cm)):,}/{int(cm.sum()):,})")
    print(f"Saved confusion matrix plot to: {output_path}")


if __name__ == "__main__":
    main()
