"""Training and evaluation pipeline using PyTorch MSELoss."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import TrajectorySplit, build_dataloaders
from .model import TrajectoryNet


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for training TrajectoryNet."""

    epochs: int = 60
    batch_size: int = 1024
    lr: float = 3e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    num_blocks: int = 3
    num_time_freqs: int = 4
    seed: int = 42


def _evaluate_epoch(
    model: TrajectoryNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            batch_n = xb.size(0)
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n
    return total_loss / max(total_samples, 1)


def compute_physical_metrics(
    model: TrajectoryNet,
    split: TrajectorySplit,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate MSE, RMSE, and MAE in physical units (meters and m/s) on the test split."""
    model.eval()
    with torch.no_grad():
        x_test = torch.from_numpy(split.test_x).to(device)
        y_true_scaled = torch.from_numpy(split.test_y).to(device)
        y_pred_scaled = model(x_test)

        y_true = split.y_scaler.inverse_transform_tensor(y_true_scaled).cpu().numpy()
        y_pred = split.y_scaler.inverse_transform_tensor(y_pred_scaled).cpu().numpy()

    err = y_pred - y_true
    pos_err = err[:, 0]
    vel_err = err[:, 1]

    return {
        "test_mse_scaled": float(np.mean((y_pred_scaled.cpu().numpy() - split.test_y) ** 2)),
        "pos_mse_m2": float(np.mean(pos_err**2)),
        "pos_rmse_m": float(np.sqrt(np.mean(pos_err**2))),
        "pos_mae_m": float(np.mean(np.abs(pos_err))),
        "vel_mse_m2_s2": float(np.mean(vel_err**2)),
        "vel_rmse_m_s": float(np.sqrt(np.mean(vel_err**2))),
        "vel_mae_m_s": float(np.mean(np.abs(vel_err))),
    }


def train_model(
    split: TrajectorySplit,
    train_cfg: TrainConfig = TrainConfig(),
    checkpoint_path: Path | None = None,
) -> tuple[TrajectoryNet, dict[str, list[float]], dict[str, float], torch.device]:
    """Train TrajectoryNet with MSE loss and return the best validation checkpoint."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = build_dataloaders(split, batch_size=train_cfg.batch_size)

    model = TrajectoryNet(
        hidden_dim=train_cfg.hidden_dim,
        num_blocks=train_cfg.num_blocks,
        num_time_freqs=train_cfg.num_time_freqs,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg.epochs,
        eta_min=1e-5,
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = xb.size(0)
            running_loss += float(loss.item()) * batch_n
            total_samples += batch_n

        scheduler.step()
        train_loss = running_loss / max(total_samples, 1)
        val_loss = _evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0 or epoch == train_cfg.epochs:
            print(
                f"Epoch {epoch:02d}/{train_cfg.epochs:02d} | "
                f"Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}"
            )

    model.load_state_dict(best_state)
    metrics = compute_physical_metrics(model, split, device)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "train_config": train_cfg,
                "x_mean": split.x_scaler.mean,
                "x_std": split.x_scaler.std,
                "y_mean": split.y_scaler.mean,
                "y_std": split.y_scaler.std,
                "metrics": metrics,
            },
            checkpoint_path,
        )

    return model, history, metrics, device
