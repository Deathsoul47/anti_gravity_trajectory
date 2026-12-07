"""Dataset splitting, standardization, and PyTorch DataLoader preparation."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class StandardScaler:
    """Feature-wise zero-mean, unit-variance scaler fit strictly on training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScaler":
        mean = values.mean(axis=0)
        std = np.where(values.std(axis=0) < 1e-8, 1.0, values.std(axis=0))
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values.astype(np.float32) - self.mean) / self.std).astype(np.float32)

    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        mean_t = torch.as_tensor(self.mean, dtype=tensor.dtype, device=tensor.device)
        std_t = torch.as_tensor(self.std, dtype=tensor.dtype, device=tensor.device)
        return tensor * std_t + mean_t


@dataclass
class TrajectorySplit:
    """Container holding trajectory-level train/val/test arrays and scalers."""

    t_eval: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    test_y0: np.ndarray
    test_v0: np.ndarray
    test_y_traj: np.ndarray
    test_v_traj: np.ndarray


def _flatten_trajectories(
    y0: np.ndarray,
    v0: np.ndarray,
    t_eval: np.ndarray,
    y_traj: np.ndarray,
    v_traj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten trajectory tensors into (N * T, 3) inputs and (N * T, 2) targets."""
    num_traj, num_steps = y_traj.shape
    y0_grid = np.repeat(y0[:, None], num_steps, axis=1).reshape(-1, 1)
    v0_grid = np.repeat(v0[:, None], num_steps, axis=1).reshape(-1, 1)
    t_grid = np.tile(t_eval[None, :], (num_traj, 1)).reshape(-1, 1)

    inputs = np.hstack([y0_grid, v0_grid, t_grid]).astype(np.float32)
    targets = np.hstack([y_traj.reshape(-1, 1), v_traj.reshape(-1, 1)]).astype(np.float32)
    return inputs, targets


def prepare_splits(
    raw_data: dict[str, np.ndarray],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> TrajectorySplit:
    """Split by trajectory index before fitting scalers to avoid temporal leakage."""
    for key in ("t_eval", "y0", "v0", "y", "v"):
        if not np.isfinite(raw_data[key]).all():
            raise ValueError(f"Non-finite values detected in dataset field '{key}'.")

    num_traj = len(raw_data["y0"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_traj)

    n_train = int(round(num_traj * train_frac))
    n_val = int(round(num_traj * val_frac))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    t_eval = raw_data["t_eval"]
    train_x_raw, train_y_raw = _flatten_trajectories(
        raw_data["y0"][train_idx],
        raw_data["v0"][train_idx],
        t_eval,
        raw_data["y"][train_idx],
        raw_data["v"][train_idx],
    )
    val_x_raw, val_y_raw = _flatten_trajectories(
        raw_data["y0"][val_idx],
        raw_data["v0"][val_idx],
        t_eval,
        raw_data["y"][val_idx],
        raw_data["v"][val_idx],
    )
    test_x_raw, test_y_raw = _flatten_trajectories(
        raw_data["y0"][test_idx],
        raw_data["v0"][test_idx],
        t_eval,
        raw_data["y"][test_idx],
        raw_data["v"][test_idx],
    )

    x_scaler = StandardScaler.fit(train_x_raw)
    y_scaler = StandardScaler.fit(train_y_raw)

    return TrajectorySplit(
        t_eval=t_eval,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        train_x=x_scaler.transform(train_x_raw),
        train_y=y_scaler.transform(train_y_raw),
        val_x=x_scaler.transform(val_x_raw),
        val_y=y_scaler.transform(val_y_raw),
        test_x=x_scaler.transform(test_x_raw),
        test_y=y_scaler.transform(test_y_raw),
        test_y0=raw_data["y0"][test_idx],
        test_v0=raw_data["v0"][test_idx],
        test_y_traj=raw_data["y"][test_idx],
        test_v_traj=raw_data["v"][test_idx],
    )


def build_dataloaders(
    split: TrajectorySplit,
    batch_size: int = 512,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for training, validation, and testing."""
    train_ds = TensorDataset(torch.from_numpy(split.train_x), torch.from_numpy(split.train_y))
    val_ds = TensorDataset(torch.from_numpy(split.val_x), torch.from_numpy(split.val_y))
    test_ds = TensorDataset(torch.from_numpy(split.test_x), torch.from_numpy(split.test_y))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
