"""Matplotlib visualization utilities for anti-gravity trajectories."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import TrajectorySplit
from .model import TrajectoryNet, predict_trajectory
from .physics import AntiGravityConfig, acceleration


def plot_acceleration_profile(
    config: AntiGravityConfig,
    output_path: Path,
    show: bool = False,
) -> None:
    """Plot vertical acceleration a(y, v=0) across altitude zones."""
    y_grid = np.linspace(0.0, 20.0, 500)
    a_zero_v = acceleration(y_grid, np.zeros_like(y_grid), config=config)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.axvspan(0.0, config.floor_altitude, color="#fef3c7", alpha=0.7, label="Floor Cushion")
    ax.axvspan(
        config.floor_altitude,
        config.lift_altitude,
        color="#fee2e2",
        alpha=0.55,
        label="Normal Gravity (< 5 m)",
    )
    ax.axvspan(
        config.lift_altitude,
        config.ceiling_altitude,
        color="#dcfce7",
        alpha=0.6,
        label="Anti-Gravity Lift (5-15 m)",
    )
    ax.axvspan(
        config.ceiling_altitude,
        20.0,
        color="#dbeafe",
        alpha=0.65,
        label="Ceiling Downward Pull (> 15 m)",
    )

    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax.axvline(config.lift_altitude, color="#16a34a", linestyle=":", linewidth=1.3)
    ax.axvline(config.ceiling_altitude, color="#2563eb", linestyle=":", linewidth=1.3)
    ax.plot(y_grid, a_zero_v, color="#0f172a", linewidth=2.4, label="Net Acceleration (v = 0)")

    ax.set_title("Custom Anti-Gravity Vertical Acceleration Profile")
    ax.set_xlabel("Vertical Position y (m)")
    ax.set_ylabel("Acceleration a(y, v=0) (m/s^2)")
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(-18.0, 14.5)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


ZONE_LABELS = [
    "Floor\n(<0.8 m)",
    "Normal Gravity\n(0.8-5 m)",
    "Anti-Gravity Lift\n(5-15 m)",
    "Ceiling Pull\n(>=15 m)",
]


def classify_altitude_zones(y: np.ndarray, config: AntiGravityConfig) -> np.ndarray:
    """Map continuous vertical positions y (m) to discrete acceleration zone indices (0..3)."""
    bins = np.array(
        [config.floor_altitude, config.lift_altitude, config.ceiling_altitude],
        dtype=np.float64,
    )
    return np.digitize(y, bins, right=False)


def compute_zone_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: AntiGravityConfig,
) -> np.ndarray:
    """Compute a 4x4 confusion matrix (rows=actual zone, cols=predicted zone)."""
    true_cls = classify_altitude_zones(y_true, config)
    pred_cls = classify_altitude_zones(y_pred, config)
    flat_idx = true_cls * 4 + pred_cls
    return np.bincount(flat_idx, minlength=16).reshape(4, 4)


def plot_zone_confusion_matrix(
    model: TrajectoryNet,
    split: TrajectorySplit,
    config: AntiGravityConfig,
    device: torch.device,
    output_path: Path,
    show: bool = False,
) -> np.ndarray:
    """Evaluate predicted vs. actual altitude-zone confusion matrix on the unseen test set."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_pred_scaled = model(x_test)
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()
        y_true = split.y_scaler.inverse_transform_tensor(
            torch.from_numpy(split.test_y).to(device)
        ).cpu().numpy()

    cm = compute_zone_confusion_matrix(y_true[:, 0], y_pred[:, 0], config)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    overall_acc = (np.trace(cm) / max(int(cm.sum()), 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Raw Counts
    im0 = axes[0].imshow(cm, cmap="Blues")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title("Altitude Zone Confusion Matrix (Counts)")
    thresh0 = cm.max() * 0.55 if cm.max() > 0 else 1.0
    for r in range(4):
        for c in range(4):
            color = "white" if cm[r, c] > thresh0 else "#0f172a"
            axes[0].text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    # Panel 2: Row-Normalized Recall (%)
    im1 = axes[1].imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=100.0)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="%")
    axes[1].set_title("Row-Normalized Recall (%)")
    for r in range(4):
        for c in range(4):
            color = "white" if cm_norm[r, c] > 55.0 else "#0f172a"
            axes[1].text(c, r, f"{cm_norm[r, c]:.1f}%", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_yticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted Zone")
        ax.set_ylabel("Actual Zone")

    fig.suptitle(
        f"Unseen Test Set Altitude-Regime Confusion Matrix (Accuracy: {overall_acc:.2f}%, N={int(cm.sum()):,})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)
    return cm


def plot_training_curves(
    history: dict[str, list[float]],
    output_path: Path,
    show: bool = False,
) -> None:
    """Plot training and validation MSE loss curves."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(epochs, history["train_loss"], label="Train MSE (scaled)", linewidth=2.0, color="#2563eb")
    ax.plot(epochs, history["val_loss"], label="Validation MSE (scaled)", linewidth=2.0, color="#ea580c")
    ax.set_yscale("log")
    ax.set_title("TrajectoryNet Training & Validation MSE Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


ZONE_LABELS = [
    "Floor\n(<0.8 m)",
    "Normal Gravity\n(0.8-5 m)",
    "Anti-Gravity Lift\n(5-15 m)",
    "Ceiling Pull\n(>=15 m)",
]


def classify_altitude_zones(y: np.ndarray, config: AntiGravityConfig) -> np.ndarray:
    """Map continuous vertical positions y (m) to discrete acceleration zone indices (0..3)."""
    bins = np.array(
        [config.floor_altitude, config.lift_altitude, config.ceiling_altitude],
        dtype=np.float64,
    )
    return np.digitize(y, bins, right=False)


def compute_zone_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: AntiGravityConfig,
) -> np.ndarray:
    """Compute a 4x4 confusion matrix (rows=actual zone, cols=predicted zone)."""
    true_cls = classify_altitude_zones(y_true, config)
    pred_cls = classify_altitude_zones(y_pred, config)
    flat_idx = true_cls * 4 + pred_cls
    return np.bincount(flat_idx, minlength=16).reshape(4, 4)


def plot_zone_confusion_matrix(
    model: TrajectoryNet,
    split: TrajectorySplit,
    config: AntiGravityConfig,
    device: torch.device,
    output_path: Path,
    show: bool = False,
) -> np.ndarray:
    """Evaluate predicted vs. actual altitude-zone confusion matrix on the unseen test set."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_pred_scaled = model(x_test)
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()
        y_true = split.y_scaler.inverse_transform_tensor(
            torch.from_numpy(split.test_y).to(device)
        ).cpu().numpy()

    cm = compute_zone_confusion_matrix(y_true[:, 0], y_pred[:, 0], config)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    overall_acc = (np.trace(cm) / max(int(cm.sum()), 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Raw Counts
    im0 = axes[0].imshow(cm, cmap="Blues")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title("Altitude Zone Confusion Matrix (Counts)")
    thresh0 = cm.max() * 0.55 if cm.max() > 0 else 1.0
    for r in range(4):
        for c in range(4):
            color = "white" if cm[r, c] > thresh0 else "#0f172a"
            axes[0].text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    # Panel 2: Row-Normalized Recall (%)
    im1 = axes[1].imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=100.0)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="%")
    axes[1].set_title("Row-Normalized Recall (%)")
    for r in range(4):
        for c in range(4):
            color = "white" if cm_norm[r, c] > 55.0 else "#0f172a"
            axes[1].text(c, r, f"{cm_norm[r, c]:.1f}%", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_yticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted Zone")
        ax.set_ylabel("Actual Zone")

    fig.suptitle(
        f"Unseen Test Set Altitude-Regime Confusion Matrix (Accuracy: {overall_acc:.2f}%, N={int(cm.sum()):,})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)
    return cm


def plot_predicted_vs_actual(
    model: TrajectoryNet,
    split: TrajectorySplit,
    config: AntiGravityConfig,
    device: torch.device,
    output_path: Path,
    num_examples: int = 4,
    show: bool = False,
) -> None:
    """Plot predicted vs. actual vertical position and velocity on unseen test trajectories."""
    # Pick diverse initial heights across the test split (low, mid-low, mid-high, high).
    order = np.argsort(split.test_y0)
    pick_positions = np.linspace(0, len(order) - 1, num_examples, dtype=int)
    selected_indices = order[pick_positions]

    fig, axes = plt.subplots(num_examples, 2, figsize=(12, 3.0 * num_examples), dpi=150, sharex=True)
    if num_examples == 1:
        axes = np.expand_dims(axes, axis=0)

    t_eval = split.t_eval
    for row, idx in enumerate(selected_indices):
        y0 = float(split.test_y0[idx])
        v0 = float(split.test_v0[idx])
        y_actual = split.test_y_traj[idx]
        v_actual = split.test_v_traj[idx]
        y_pred, v_pred = predict_trajectory(
            model,
            y0=y0,
            v0=v0,
            t_eval=t_eval,
            x_scaler=split.x_scaler,
            y_scaler=split.y_scaler,
            device=device,
        )

        ax_pos = axes[row, 0]
        ax_pos.axhline(config.lift_altitude, color="#16a34a", linestyle=":", linewidth=1.0, alpha=0.8)
        ax_pos.axhline(config.ceiling_altitude, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.8)
        ax_pos.plot(t_eval, y_actual, label="Actual (RK4)", color="#0f172a", linewidth=2.2)
        ax_pos.plot(t_eval, y_pred, label="Predicted (PyTorch NN)", color="#ef4444", linestyle="--", linewidth=2.0)
        ax_pos.set_ylabel("Position y (m)")
        ax_pos.set_title(f"Test Trajectory {row + 1}: y0={y0:.2f} m, v0={v0:.2f} m/s")
        ax_pos.grid(True, alpha=0.25)
        if row == 0:
            ax_pos.legend(loc="upper right", fontsize=8.5)

        ax_vel = axes[row, 1]
        ax_vel.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7)
        ax_vel.plot(t_eval, v_actual, label="Actual (RK4)", color="#0f172a", linewidth=2.2)
        ax_vel.plot(t_eval, v_pred, label="Predicted (PyTorch NN)", color="#2563eb", linestyle="--", linewidth=2.0)
        ax_vel.set_ylabel("Velocity v (m/s)")
        pos_rmse = float(np.sqrt(np.mean((y_pred - y_actual) ** 2)))
        vel_rmse = float(np.sqrt(np.mean((v_pred - v_actual) ** 2)))
        ax_vel.set_title(f"Pos RMSE={pos_rmse:.3f} m | Vel RMSE={vel_rmse:.3f} m/s")
        ax_vel.grid(True, alpha=0.25)
        if row == 0:
            ax_vel.legend(loc="upper right", fontsize=8.5)

    axes[-1, 0].set_xlabel("Time t (s)")
    axes[-1, 1].set_xlabel("Time t (s)")
    fig.suptitle("Predicted vs. Actual Vertical Position and Velocity (Unseen Test Trajectories)", fontsize=13, y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


ZONE_LABELS = [
    "Floor\n(<0.8 m)",
    "Normal Gravity\n(0.8-5 m)",
    "Anti-Gravity Lift\n(5-15 m)",
    "Ceiling Pull\n(>=15 m)",
]


def classify_altitude_zones(y: np.ndarray, config: AntiGravityConfig) -> np.ndarray:
    """Map continuous vertical positions y (m) to discrete acceleration zone indices (0..3)."""
    bins = np.array(
        [config.floor_altitude, config.lift_altitude, config.ceiling_altitude],
        dtype=np.float64,
    )
    return np.digitize(y, bins, right=False)


def compute_zone_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: AntiGravityConfig,
) -> np.ndarray:
    """Compute a 4x4 confusion matrix (rows=actual zone, cols=predicted zone)."""
    true_cls = classify_altitude_zones(y_true, config)
    pred_cls = classify_altitude_zones(y_pred, config)
    flat_idx = true_cls * 4 + pred_cls
    return np.bincount(flat_idx, minlength=16).reshape(4, 4)


def plot_zone_confusion_matrix(
    model: TrajectoryNet,
    split: TrajectorySplit,
    config: AntiGravityConfig,
    device: torch.device,
    output_path: Path,
    show: bool = False,
) -> np.ndarray:
    """Evaluate predicted vs. actual altitude-zone confusion matrix on the unseen test set."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_pred_scaled = model(x_test)
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()
        y_true = split.y_scaler.inverse_transform_tensor(
            torch.from_numpy(split.test_y).to(device)
        ).cpu().numpy()

    cm = compute_zone_confusion_matrix(y_true[:, 0], y_pred[:, 0], config)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    overall_acc = (np.trace(cm) / max(int(cm.sum()), 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Raw Counts
    im0 = axes[0].imshow(cm, cmap="Blues")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title("Altitude Zone Confusion Matrix (Counts)")
    thresh0 = cm.max() * 0.55 if cm.max() > 0 else 1.0
    for r in range(4):
        for c in range(4):
            color = "white" if cm[r, c] > thresh0 else "#0f172a"
            axes[0].text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    # Panel 2: Row-Normalized Recall (%)
    im1 = axes[1].imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=100.0)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="%")
    axes[1].set_title("Row-Normalized Recall (%)")
    for r in range(4):
        for c in range(4):
            color = "white" if cm_norm[r, c] > 55.0 else "#0f172a"
            axes[1].text(c, r, f"{cm_norm[r, c]:.1f}%", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_yticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted Zone")
        ax.set_ylabel("Actual Zone")

    fig.suptitle(
        f"Unseen Test Set Altitude-Regime Confusion Matrix (Accuracy: {overall_acc:.2f}%, N={int(cm.sum()):,})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)
    return cm


def plot_phase_and_parity(
    model: TrajectoryNet,
    split: TrajectorySplit,
    device: torch.device,
    output_path: Path,
    show: bool = False,
) -> None:
    """Plot phase-space trajectories (y vs v) and parity scatter across the test set."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_pred_scaled = model(x_test)
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()
        y_true = split.y_scaler.inverse_transform_tensor(torch.from_numpy(split.test_y).to(device)).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=150)

    # Panel 1: Phase portrait of 3 representative trajectories
    order = np.argsort(split.test_y0)
    picks = order[np.linspace(0, len(order) - 1, 3, dtype=int)]
    colors = ["#dc2626", "#16a34a", "#2563eb"]
    for idx, color in zip(picks, colors):
        y0 = float(split.test_y0[idx])
        v0 = float(split.test_v0[idx])
        y_act = split.test_y_traj[idx]
        v_act = split.test_v_traj[idx]
        y_hat, v_hat = predict_trajectory(
            model, y0, v0, split.t_eval, split.x_scaler, split.y_scaler, device
        )
        axes[0].plot(y_act, v_act, color=color, linewidth=2.0, alpha=0.85, label=f"Actual y0={y0:.1f}")
        axes[0].plot(y_hat, v_hat, color=color, linestyle="--", linewidth=1.8, alpha=0.95)
        axes[0].scatter([y0], [v0], color=color, s=30, zorder=5)
    axes[0].set_title("Phase Portrait (Solid=Actual, Dashed=Pred)")
    axes[0].set_xlabel("Position y (m)")
    axes[0].set_ylabel("Velocity v (m/s)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel 2: Position parity plot
    axes[1].scatter(y_true[:, 0], y_pred[:, 0], s=4, alpha=0.25, color="#ef4444")
    lims_y = [float(y_true[:, 0].min()), float(y_true[:, 0].max())]
    axes[1].plot(lims_y, lims_y, "k--", linewidth=1.2)
    axes[1].set_title("Position Parity (Test Set)")
    axes[1].set_xlabel("Actual y (m)")
    axes[1].set_ylabel("Predicted y (m)")
    axes[1].grid(True, alpha=0.25)

    # Panel 3: Velocity parity plot
    axes[2].scatter(y_true[:, 1], y_pred[:, 1], s=4, alpha=0.25, color="#2563eb")
    lims_v = [float(y_true[:, 1].min()), float(y_true[:, 1].max())]
    axes[2].plot(lims_v, lims_v, "k--", linewidth=1.2)
    axes[2].set_title("Velocity Parity (Test Set)")
    axes[2].set_xlabel("Actual v (m/s)")
    axes[2].set_ylabel("Predicted v (m/s)")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


ZONE_LABELS = [
    "Floor\n(<0.8 m)",
    "Normal Gravity\n(0.8-5 m)",
    "Anti-Gravity Lift\n(5-15 m)",
    "Ceiling Pull\n(>=15 m)",
]


def classify_altitude_zones(y: np.ndarray, config: AntiGravityConfig) -> np.ndarray:
    """Map continuous vertical positions y (m) to discrete acceleration zone indices (0..3)."""
    bins = np.array(
        [config.floor_altitude, config.lift_altitude, config.ceiling_altitude],
        dtype=np.float64,
    )
    return np.digitize(y, bins, right=False)


def compute_zone_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: AntiGravityConfig,
) -> np.ndarray:
    """Compute a 4x4 confusion matrix (rows=actual zone, cols=predicted zone)."""
    true_cls = classify_altitude_zones(y_true, config)
    pred_cls = classify_altitude_zones(y_pred, config)
    flat_idx = true_cls * 4 + pred_cls
    return np.bincount(flat_idx, minlength=16).reshape(4, 4)


def plot_zone_confusion_matrix(
    model: TrajectoryNet,
    split: TrajectorySplit,
    config: AntiGravityConfig,
    device: torch.device,
    output_path: Path,
    show: bool = False,
) -> np.ndarray:
    """Evaluate predicted vs. actual altitude-zone confusion matrix on the unseen test set."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_pred_scaled = model(x_test)
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()
        y_true = split.y_scaler.inverse_transform_tensor(
            torch.from_numpy(split.test_y).to(device)
        ).cpu().numpy()

    cm = compute_zone_confusion_matrix(y_true[:, 0], y_pred[:, 0], config)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    overall_acc = (np.trace(cm) / max(int(cm.sum()), 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Raw Counts
    im0 = axes[0].imshow(cm, cmap="Blues")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title("Altitude Zone Confusion Matrix (Counts)")
    thresh0 = cm.max() * 0.55 if cm.max() > 0 else 1.0
    for r in range(4):
        for c in range(4):
            color = "white" if cm[r, c] > thresh0 else "#0f172a"
            axes[0].text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    # Panel 2: Row-Normalized Recall (%)
    im1 = axes[1].imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=100.0)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="%")
    axes[1].set_title("Row-Normalized Recall (%)")
    for r in range(4):
        for c in range(4):
            color = "white" if cm_norm[r, c] > 55.0 else "#0f172a"
            axes[1].text(c, r, f"{cm_norm[r, c]:.1f}%", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_yticklabels(ZONE_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted Zone")
        ax.set_ylabel("Actual Zone")

    fig.suptitle(
        f"Unseen Test Set Altitude-Regime Confusion Matrix (Accuracy: {overall_acc:.2f}%, N={int(cm.sum()):,})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)
    return cm
